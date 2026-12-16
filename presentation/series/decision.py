"""Presentation series decision."""

from __future__ import annotations

from typing import cast

from data import (
    DAY_SHAPES,
)
from domain.configuration import PlannerState
from domain.demand import project_demand_multiplier
from engine.inference.constants import DATA_BATCH_SIZES
from engine.inference.decision import compute_decision
from engine.inference.sweeps import iter_resolved_models
from presentation.formatting import short_model_name
from presentation.series.shared import _hardware_label

DECISION_LENGTHS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def decision_use_cases(state: PlannerState) -> list[dict]:
    """Decision use cases with their input length and peak-hour arrival rate.

    Interactive rows peak at their day shape's busiest hour; batch rows are shown
    at their mean rate, since they fill whatever hours are free.
    """
    rows = []
    for project in state.projects:
        if project.workload_kind != "decision":
            continue
        length = max(1, round(float(project.scale_kind.get("token_multiplier", 1) or 1)))
        per_day = max(0.0, float(project.tokens_day)) * project_demand_multiplier(state, project)
        per_day /= length
        if project.batch_eligible:
            peak_over_mean, when = 1.0, "Batch"
        else:
            shape = DAY_SHAPES.get(project.day_shape) or DAY_SHAPES["workday"]
            weights = cast(list[float], shape["weights"])
            total = sum(weights)
            peak_over_mean = max(weights) * len(weights) / total if total else 1.0
            when = str(shape["label"])
        rows.append(
            {
                "name": project.name,
                "len": length,
                "per_day": round(per_day),
                "peak_rps": per_day / 86400.0 * peak_over_mean,
                "when": when,
                "batch": bool(project.batch_eligible),
            }
        )
    return rows


def chart_decision_latency(
    state: PlannerState, suffix: str = "", lengths: list[int] | None = None
) -> list[dict]:
    """Per decision model: capacity and single-request time at each input length.

    The client draws mean response time against arrival rate from these two
    numbers with a queue model. Decision models are compute-bound even one
    request at a time, so batching adds little throughput; waiting in line is
    what bends the curve near capacity.
    """
    datasets = []
    for am, gpu in iter_resolved_models(state):
        model = am.model
        if not model.is_decision_model:
            continue
        strat = (am.prefill_tp, am.prefill_pp, am.prefill_dp)
        points = []
        for length in lengths or DECISION_LENGTHS:
            best = None
            single = None
            for bs in DATA_BATCH_SIZES:
                result = compute_decision(
                    model,
                    strat,
                    bs,
                    length,
                    gpu,
                    state.mu,
                    state.profiled_non_kv_gb,
                    am.prec,
                    state.prefill_efficiency,
                )
                if result is None:
                    continue
                if single is None:
                    single = result
                if best is None or result.decisions_per_second > best.decisions_per_second:
                    best = result
            points.append(
                {
                    "x": length,
                    "y": best.decisions_per_second if best else None,
                    "service_ms": single.service_time * 1000 if single else None,
                }
            )
        datasets.append(
            {
                "label": model.name + suffix,
                "short_label": short_model_name(model.name) + suffix,
                "hardware": _hardware_label(am, gpu),
                "color": model.color,
                "borderColor": model.color,
                "data": points,
            }
        )
    return datasets
