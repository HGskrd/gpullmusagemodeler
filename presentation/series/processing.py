"""Presentation series processing."""

from __future__ import annotations

from typing import Optional

from data import (
    DIST_PRESETS,
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
)
from domain.distributions import avg_dist
from engine.inference.attention import context_supported
from engine.inference.constants import DATA_BATCH_SIZES, PROCESSING_PARETO_COLORS
from engine.inference.processing import DataPhases, compute_data
from engine.inference.runtime import spec_runtime_for
from engine.inference.sweeps import is_decode_pareto_model, iter_resolved_models
from presentation.series.shared import _fleet_hardware_label, _hardware_label, _label, _style


def chart_data_processing(
    state, batch_sizes: Optional[list[int]] = None, panel_suffix: str = ""
) -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""
    il, ol = state.task_il, state.task_ol
    batch_sizes = batch_sizes or DATA_BATCH_SIZES

    for am, gpu in iter_resolved_models(state):
        model = am.model
        if model.is_decision_model or getattr(model, "embedding_profile", None) is not None:
            continue
        pts = []
        for bs in batch_sizes:
            result = compute_data(
                model,
                (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                (am.tp, am.pp, am.dp),
                bs,
                il,
                ol,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefix_hit_rate,
                state.prefill_efficiency,
                state.decode_efficiency,
                spec_runtime_for(state, am, model),
            )
            pts.append({"x": bs, "y": result.tps if result else None})
        datasets.append(
            {
                "label": _label(am, model, panel_suffix),
                "hardware": _hardware_label(am, gpu),
                "data": pts,
                **_style(model, is_b),
                "fill": not is_b,
            }
        )

    agg = []
    for bs in batch_sizes:
        total = 0
        for am, gpu in iter_resolved_models(state):
            model = am.model
            if model.is_decision_model or getattr(model, "embedding_profile", None) is not None:
                continue
            result = compute_data(
                model,
                (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                (am.tp, am.pp, am.dp),
                bs,
                il,
                ol,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefix_hit_rate,
                state.prefill_efficiency,
                state.decode_efficiency,
                spec_runtime_for(state, am, model),
            )
            if result:
                total += result.tps
        agg.append({"x": bs, "y": total or None})
    datasets.append(
        {
            "label": f"Node total{panel_suffix}",
            "data": agg,
            "borderColor": "#ddd",
            "borderWidth": 2,
            "borderDash": [5, 3],
            "fill": False,
            "tension": 0.3,
            "pointRadius": 1.5,
            "spanGaps": False,
            "_isAggregate": True,
        }
    )
    return datasets


def chart_processing_pareto(
    state, batch_sizes: Optional[list[int]] = None, panel_suffix: str = ""
) -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""
    batch_sizes = batch_sizes or DATA_BATCH_SIZES
    deployed = [
        (am, gpu) for am, gpu in iter_resolved_models(state) if is_decode_pareto_model(am.model)
    ]
    hardware_label = _fleet_hardware_label(deployed)
    prefill_eff = state.prefill_efficiency
    decode_eff = state.decode_efficiency
    eligible = []
    for am, gpu in deployed:
        model = am.model
        eligible.append(
            (
                am,
                model,
                gpu,
                (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                (am.tp, am.pp, am.dp),
                spec_runtime_for(state, am, model),
                DataPhases(prefill={}, decode={}),
            )
        )

    for idx, (preset_name, preset) in enumerate(DIST_PRESETS.items()):
        in_len = avg_dist(preset["in"], INPUT_BUCKETS)
        out_len = avg_dist(preset["out"], OUTPUT_BUCKETS)
        tokens_per_req = in_len + out_len
        pts = []
        for bs in batch_sizes:
            total_tps = 0
            unavailable_reasons = set()
            for am, model, gpu, prefill_strat, decode_strat, spec, phases in eligible:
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
                    state.prefix_hit_rate,
                    prefill_eff,
                    decode_eff,
                    spec,
                    phases=phases,
                )
                if result:
                    total_tps += result.tps
                else:
                    unavailable_reasons.add(
                        "context_limit"
                        if not context_supported(model, in_len, out_len)
                        else "memory_or_execution_limit"
                    )
            total_rps = (total_tps / tokens_per_req) if tokens_per_req > 0 else 0.0
            pts.append(
                {
                    "x": bs,
                    "y": round(total_rps * 100) / 100 if total_tps else None,
                    "rps": round(total_rps * 100) / 100 if total_tps else None,
                    "tps": total_tps or None,
                    "unavailable_reason": ",".join(sorted(unavailable_reasons))
                    if not total_tps
                    else None,
                    "in_len": in_len,
                    "out_len": out_len,
                    "workload": preset_name,
                }
            )

        color = PROCESSING_PARETO_COLORS[idx % len(PROCESSING_PARETO_COLORS)]
        datasets.append(
            {
                "label": f"{preset_name}{panel_suffix}",
                "hardware": hardware_label,
                "data": pts,
                "borderColor": color,
                "backgroundColor": color + "12",
                "borderWidth": 1.5 if is_b else 2,
                "borderDash": [5, 3] if is_b else [],
                "fill": False,
                "tension": 0.3,
                "pointRadius": 2.5,
                "spanGaps": False,
            }
        )
    return datasets
