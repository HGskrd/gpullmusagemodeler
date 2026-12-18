"""Presentation series caching."""

from __future__ import annotations

from engine.inference.constants import DATA_BATCH_SIZES
from engine.inference.processing import DataPhases, compute_data, compute_data_capacity
from engine.inference.runtime import spec_runtime_for
from engine.inference.sweeps import batch_axis_sweep, is_decode_pareto_model, iter_resolved_models
from engine.market.demand import workload_profile
from presentation.formatting import short_model_name
from presentation.series.shared import _hardware_label, _style

PROMPT_CACHE_HIT_SWEEP = tuple(round(i * 0.05, 2) for i in range(20))  # 0%..95%


def chart_prompt_caching(state, panel_suffix: str = "") -> dict:
    """Prototype: tokens a fixed deployment serves at full load against cache hit rate.

    Unlimited demand: every deployment runs at its best batch size. Uses the
    planner's data-path math (``compute_data``): a cached prefix skips prefill
    compute but stays resident in KV (one copy per sequence; sharing one prefix
    across concurrent sequences is not simulated), so throughput rises until
    memory or decode becomes the limit.
    """
    is_b = panel_suffix != ""
    profile = workload_profile(state)
    in_len, out_len = int(profile["in_len"]), int(profile["out_len"])
    prefill_eff = state.prefill_efficiency
    decode_eff = state.decode_efficiency
    datasets: list[dict] = []
    for am, gpu in iter_resolved_models(state):
        model = am.model
        if not is_decode_pareto_model(model):
            continue
        spec = spec_runtime_for(state, am, model)
        prefill_strat = (am.prefill_tp, am.prefill_pp, am.prefill_dp)
        decode_strat = (am.tp, am.pp, am.dp)
        phases = DataPhases(prefill={}, decode={})
        pts: list[dict] = []
        for hit in PROMPT_CACHE_HIT_SWEEP:
            best = None
            # Cached KV stays resident. AttnRes scratch, however, only
            # scales with the fresh suffix and may change the batch cap.
            cap = compute_data_capacity(
                model,
                prefill_strat,
                decode_strat,
                in_len,
                out_len,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                hit,
                prefill_eff,
                decode_eff,
                spec,
                phases=phases,
            )
            for bs in batch_axis_sweep([cap], DATA_BATCH_SIZES):
                if bs > cap:
                    break
                result = compute_data(
                    model,
                    prefill_strat,
                    decode_strat,
                    bs,
                    in_len,
                    out_len,
                    gpu,
                    state.mu,
                    state.profiled_non_kv_gb,
                    am.prec,
                    hit,
                    prefill_eff,
                    decode_eff,
                    spec,
                    phases=phases,
                )
                if result and result.rps > 0 and (best is None or result.rps > best[1].rps):
                    best = (bs, result)
            if best is None:
                pts.append({"x": round(hit * 100), "y": None, "max_batch": cap})
                continue
            bs, result = best
            pts.append(
                {
                    "x": round(hit * 100),
                    "y": round(result.rps * (in_len + out_len)),
                    "rps": result.rps,
                    "batch": bs,
                    "max_batch": cap,
                    "uncached_tps": result.rps * in_len * (1.0 - hit),
                    "cached_tps": result.rps * in_len * hit,
                    "output_tps": result.rps * out_len,
                }
            )
        if not any(point["y"] is not None for point in pts):
            continue
        rated = [p for p in pts if p.get("rps")]
        ceiling_x = None
        if rated:
            peak = max(p["rps"] for p in rated)
            ceiling_x = next(p["x"] for p in rated if p["rps"] >= 0.99 * peak)
        # Keep the cold capacity as a series-level compatibility field.
        max_batch = pts[0]["max_batch"]
        label = f"{short_model_name(model.name)}{panel_suffix}"
        if any(series["label"] == label for series in datasets):
            label += f" (assignment {am.uid})"
        datasets.append(
            {
                "label": label,
                "hardware": _hardware_label(am, gpu),
                "gpu_count": am.gpu_count,
                "max_batch": max_batch,
                "data": pts,
                "ceiling_x": ceiling_x,
                **_style(model, is_b),
            }
        )
    return {
        "datasets": datasets,
        "current_hit": round(min(max(state.prefix_hit_rate, 0.0), 1.0) * 100, 1),
        "in_len": in_len,
        "out_len": out_len,
    }
