"""Engine market supply."""

from __future__ import annotations

import math
from typing import cast

from data import (
    CORPO_CLOUD_DEFAULT,
    DAY_SHAPES,
    DEFAULT_COUNTRY,
    carbon_intensity_avg,
    effective_quality,
)
from data.use_case_modalities import model_workload_kind
from domain.demand import project_demand_multiplier
from engine.inference.constants import DATA_BATCH_SIZES, NIGHT_HOURS
from engine.inference.processing import compute_data_capacity
from engine.inference.runtime import spec_runtime_for
from engine.inference.sweeps import batch_axis_sweep, iter_resolved_models
from engine.market.capacity import _best_deployment_result_for_model, native_deployment_capacity
from engine.market.demand import (
    HOURS,
    _day_shape_shares,
    project_workload_profile,
    workload_profile,
)
from engine.market.results import _ProjectionContext


def _build_model_supply(state, profile, prefix_hit_rate, peak_factor_eff) -> list[dict]:
    """For each deployed model, compute peak RPS, tokens/day at full load, and internal $/M.

    Capacity is booked hour by hour: each deployment can serve 1/24 of its full-load
    daily tokens in every hour. ``daily_tokens_cap`` is that 24-hour full-load total;
    the internal price still spreads GPU cost over the portfolio's effective peak, so
    it reflects tokens the fleet can actually sell given when demand arrives.
    """
    tokens_per_req = max(1.0, profile["tokens_per_request"])
    pool_rate = {gp.uid: gp.cost_per_gpu_hour * 24.0 for gp in state.gpus}
    pool_country = {gp.uid: getattr(gp, "country", DEFAULT_COUNTRY) for gp in state.gpus}
    day_shape = (
        DAY_SHAPES.get(getattr(state, "projection_day_shape", "workday")) or DAY_SHAPES["workday"]
    )
    day_weights = cast(list[float], day_shape["weights"]) or [1.0] * 24
    night_weights = [1.0 if h in NIGHT_HOURS else 0.0 for h in range(24)]
    supply = []
    active_kinds = {project.workload_kind for project in state.projects} | {"llm"}
    for am, gpu in iter_resolved_models(state):
        if model_workload_kind(am.model) not in active_kinds:
            continue
        if am.model.is_decision_model:
            # A synthetic one-question request can advertise capacity even
            # when none of this deployment's projects can run. Report the
            # highest daily capacity among actual shapes with its matching
            # request rate. Allocation still books each shape separately.
            daily_tokens_cap, peak_rps = max(
                (
                    native_deployment_capacity(state, am, gpu, project_workload_profile(p, {}))
                    for p in state.projects
                    if p.workload_kind == "decision"
                ),
                default=(0.0, 0.0),
            )
        elif model_workload_kind(am.model) != "llm":
            native_profile = {
                "in_len": min(512, am.model.max_context_tokens),
                "out_len": 0.0,
                "tokens_per_request": 1.0,
            }
            daily_tokens_cap, peak_rps = native_deployment_capacity(state, am, gpu, native_profile)
        else:
            spec = spec_runtime_for(state, am, am.model)
            cap = compute_data_capacity(
                am.model,
                (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                (am.tp, am.pp, am.dp),
                profile["in_len"],
                profile["out_len"],
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                prefix_hit_rate,
                state.prefill_efficiency,
                state.decode_efficiency,
                spec,
            )
            batch_sizes = batch_axis_sweep([cap], DATA_BATCH_SIZES)
            best = _best_deployment_result_for_model(
                state, am, gpu, profile["in_len"], profile["out_len"], batch_sizes
            )
            peak_rps = best.rps if (best and best.rps > 0) else 0.0
        if model_workload_kind(am.model) == "llm":
            daily_tokens_cap = peak_rps * 3600.0 * 24.0 * tokens_per_req if peak_rps > 0 else 0.0
        sellable_tokens = daily_tokens_cap / max(peak_factor_eff, 1.0)
        cost_known = pool_rate.get(am.gpu_uid, 0.0) > 0
        gpu_cost_day = pool_rate[am.gpu_uid] * am.gpu_count if cost_known else math.inf
        internal_pm = (gpu_cost_day * 1e6 / sellable_tokens) if sellable_tokens > 0 else math.inf
        country = pool_country.get(am.gpu_uid, DEFAULT_COUNTRY)
        grid_day = carbon_intensity_avg(country, day_weights)
        grid_night = carbon_intensity_avg(country, night_weights)
        supply.append(
            {
                "am": am,
                "am_uid": am.uid,
                "gpu": gpu,
                "gpu_uid": am.gpu_uid,
                "gpu_count": am.gpu_count,
                "model": am.model,
                "quality": float(am.model.quality),
                "effective_quality": effective_quality(am.model),
                "quality_confidence": min(
                    max(float(getattr(am.model, "quality_confidence", 1.0)), 0.0), 1.0
                ),
                "token_efficiency": max(float(am.model.token_efficiency), 1e-6),
                "peak_rps": peak_rps,
                "daily_tokens_cap": daily_tokens_cap,
                # Unbooked share of the full-load day, per hour (each hour starts at 1/24).
                "remaining_h": [1.0 / HOURS] * HOURS,
                "used_fraction": 0.0,
                "served_tokens": 0.0,
                "gpu_cost_day": gpu_cost_day,
                "cost_known": cost_known,
                "internal_pm": internal_pm,
                # These are accumulated with each project's own task shape while routing.
                "served_tasks": 0.0,
                "served_co2_g_day": 0.0,
                "served_co2_g_night": 0.0,
                "country": country,
                "grid_gco2_per_kwh_day": grid_day,
                "grid_gco2_per_kwh_night": grid_night,
                "runnable": peak_rps > 0,
            }
        )
    return supply


def build_supply(state) -> _ProjectionContext:
    """Resolve workload shape, peak demand, and per-deployment daily supply."""
    profile = workload_profile(state)
    prefix_hit_rate = min(max(state.prefix_hit_rate, 0.0), 1.0)
    corpo_cloud = getattr(state, "corpo_cloud", CORPO_CLOUD_DEFAULT)
    day_shape = DAY_SHAPES.get(state.projection_day_shape) or DAY_SHAPES["workday"]

    # Interactive use cases arrive on their own day shape; batch use cases run in
    # whatever hours are free. The portfolio's effective peak/mean is the busiest
    # interactive hour against the whole day's demand (never below 1).
    projects = tuple(state.projects)
    interactive_h = [0.0] * HOURS
    total_demand = 0.0
    batch_demand = 0.0
    for p in projects:
        demand = max(0.0, p.tokens_day) * project_demand_multiplier(state, p)
        total_demand += demand
        if p.batch_eligible:
            batch_demand += demand
            continue
        for h, share in enumerate(_day_shape_shares(p.day_shape)):
            interactive_h[h] += demand * share
    interactive_demand = total_demand - batch_demand
    peak_factor = max(interactive_h) * HOURS / interactive_demand if interactive_demand > 0 else 1.0
    batch_share = (batch_demand / total_demand) if total_demand > 0 else 0.0
    night_batching = True
    peak_factor_eff = (
        max(max(interactive_h) * HOURS / total_demand, 1.0) if total_demand > 0 else 1.0
    )
    supply = _build_model_supply(state, profile, prefix_hit_rate, peak_factor_eff)
    return _ProjectionContext(
        state=state,
        profile=profile,
        prefix_hit_rate=prefix_hit_rate,
        corpo_cloud=corpo_cloud,
        day_shape=day_shape,
        peak_factor=peak_factor,
        batch_share=batch_share,
        night_batching=night_batching,
        peak_factor_eff=peak_factor_eff,
        supply=tuple(supply),
        projects=projects,
    )
