"""Engine market projection."""

from __future__ import annotations

import copy

from data.use_case_modalities import model_workload_kind, workload_unit
from engine.inference.constants import MARGINAL_RECOMMENDATION_LIMIT
from engine.inference.sweeps import iter_resolved_models
from engine.market.allocation import allocate_capacity, classify_demand
from engine.market.environment import calculate_environmental_impact
from engine.market.outcomes import price_outcomes
from engine.market.results import ModelUtilization, ProjectionResult, _ProjectionContext
from engine.market.supply import build_supply
from engine.placement.expansion import apply_gpu_expansion


def _capacity_by_unit(models: tuple[ModelUtilization, ...]) -> dict[str, dict[str, float]]:
    totals: dict[str, dict[str, float]] = {}
    for model in models:
        row = model.to_dict()
        unit = workload_unit(model_workload_kind(row["model"]))
        entry = totals.setdefault(unit, {"capacity": 0.0, "consumed": 0.0})
        entry["capacity"] += row["daily_tokens_cap"]
        entry["consumed"] += row["served_tokens"]
    return totals


def summarize_projection(
    context: _ProjectionContext, include_recommendations: bool = True
) -> ProjectionResult:
    """Build the stable public projection result from the completed stages."""
    if context.fates is None:
        raise ValueError("Projection outcomes must be priced before summarization.")
    metrics = context.metrics
    recommendations = (
        _marginal_gpu_recommendations(
            context.state,
            metrics["margin_day"],
            metrics["value_cloud"],
            metrics["value_destroyed"],
            context.fates.served_tokens_day,
        )
        if include_recommendations and metrics["economics_complete"]
        else []
    )
    payload = {
        "ready": bool(context.supply) and bool(context.project_outcomes),
        "has_supply": bool(context.supply),
        "has_demand": bool(context.project_outcomes),
        "corpo_cloud": context.corpo_cloud,
        "day_shape_label": context.day_shape["label"],
        "day_shape_note": context.day_shape.get("note", ""),
        "peak_factor": context.peak_factor,
        "peak_factor_eff": context.peak_factor_eff,
        "batch_share": context.batch_share,
        "night_batching": context.night_batching,
        "projects": [outcome.to_dict() for outcome in context.project_outcomes],
        "models": [utilization.to_dict() for utilization in context.model_utilizations],
        "fates": context.fates.to_dict(),
        "value_served_day": metrics["value_served"],
        "value_spilled_day": metrics["value_spilled"],
        "value_leaked_day": metrics["value_leaked"],
        "value_destroyed_day": metrics["value_destroyed"],
        "value_cloud_day": metrics["value_cloud"],
        "value_lost_day": metrics["value_lost"],
        "avoidable_cloud_outflow_day": metrics["value_cloud"],
        "volumes_by_unit": metrics["volumes_by_unit"],
        "mixed_workload_units": metrics["mixed_workload_units"],
        "workload_unit": metrics["workload_unit"],
        "capacity_by_unit": _capacity_by_unit(context.model_utilizations),
        "cost_day": metrics["cost_day"],
        "known_cost_day": metrics["known_cost_day"],
        "economics_complete": metrics["economics_complete"],
        "cost_per_m_served": metrics["cost_per_m_served"],
        "co2_kg_day_total": metrics["co2_kg_day_total"],
        "co2_g_per_task_avg": metrics["co2_g_per_task_avg"],
        "margin_day": metrics["margin_day"],
        "coverage": metrics["revenue_multiple"],
        "revenue_multiple": metrics["revenue_multiple"],
        "token_coverage": metrics["token_coverage"],
        "value_capture_rate": metrics["value_capture_rate"],
        "baseline_tokens_day": metrics["baseline_tokens_total"],
        "latent_active_tokens_day": metrics["latent_active_tokens_total"],
        "recommendations": recommendations,
        "total_gpus_used": sum(row["gpu_count"] for row in context.supply),
        "total_gpus": sum(pool.count for pool in context.state.gpus),
        "total_cap_tokens_day": metrics["total_cap_tokens_day"],
        "actual_served_tokens": metrics["actual_served_tokens"],
        "utilization": metrics["utilization"],
        "workload_in_len": context.profile["in_len"],
        "workload_out_len": context.profile["out_len"],
    }
    return ProjectionResult.from_dict(payload)


def compute_projection_result(state, include_recommendations: bool = True) -> ProjectionResult:
    """Run the pure projection stages and return the typed result."""
    supplied = build_supply(state)
    classified = classify_demand(supplied)
    allocated = allocate_capacity(classified)
    priced = price_outcomes(allocated)
    impacted = calculate_environmental_impact(priced)
    return summarize_projection(impacted, include_recommendations)


def compute_revenue_projection(state, include_recommendations: bool = True) -> dict:
    """Compatibility adapter returning the historical nested-dict payload."""
    return compute_projection_result(state, include_recommendations).to_dict()


def _marginal_gpu_recommendations(
    state,
    base_margin: float,
    base_cloud: float,
    base_destroyed: float,
    base_served_tokens: float,
) -> list[dict]:
    """Estimate the best one-GPU expansions for currently deployed models.

    Run the same service operation used by Apply on a detached state. Whole-system
    purchase increments and assignment retuning are therefore priced identically.
    """
    seen: set[tuple[int, int]] = set()
    rows: list[dict] = []
    for am, _gpu in iter_resolved_models(state):
        key = (am.uid, am.gpu_uid)
        if key in seen:
            continue
        seen.add(key)

        sim = copy.deepcopy(state)
        sim_am = next((m for m in sim.models if m.uid == am.uid), None)
        sim_gp = next((gp for gp in sim.gpus if gp.uid == am.gpu_uid), None)
        if sim_am is None or sim_gp is None:
            continue

        try:
            apply_gpu_expansion(sim, sim_am.uid, 1)
        except ValueError:
            # A pool already at its purchase limit cannot be expanded.
            continue
        projected = compute_revenue_projection(sim, include_recommendations=False)
        margin_gain = projected["margin_day"] - base_margin
        cloud_reduced = max(0.0, base_cloud - projected["value_cloud_day"])
        destroyed_reduced = max(0.0, base_destroyed - projected["value_destroyed_day"])
        score = margin_gain + 0.25 * cloud_reduced + 0.50 * destroyed_reduced
        if score <= 0 and margin_gain <= 0 and cloud_reduced <= 0 and destroyed_reduced <= 0:
            continue
        rows.append(
            {
                "model_name": sim_am.model.name,
                "gpu_name": sim_gp.gpu.name,
                "gpu_uid": sim_gp.uid,
                "am_uid": sim_am.uid,
                "added_gpus": 1,
                "purchased_gpus": sim_gp.count - state.find_gpu(am.gpu_uid).count,
                "new_gpu_count": sim_am.gpu_count,
                "margin_gain_day": margin_gain,
                "cloud_reduced_day": cloud_reduced,
                "destroyed_reduced_day": destroyed_reduced,
                "served_gain_tokens": max(
                    0.0, projected["fates"]["served_tokens"] - base_served_tokens
                ),
                "score": score,
            }
        )

    rows.sort(key=lambda r: (-r["score"], -r["margin_gain_day"], r["model_name"]))
    return rows[:MARGINAL_RECOMMENDATION_LIMIT]
