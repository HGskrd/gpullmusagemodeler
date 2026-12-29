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
from engine.market.demand import project_workload_profile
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
        profile = project_workload_profile(project, {})
        length = max(1, round(profile["in_len"]))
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
                "task_primitive": profile["task_primitive"],
                "questions_per_request": profile["questions_per_request"],
                "options_per_question": profile["options_per_question"],
                "per_day": round(per_day),
                "peak_rps": per_day / 86400.0 * peak_over_mean,
                "when": when,
                "batch": bool(project.batch_eligible),
            }
        )
    return rows


def chart_decision_latency(
    state: PlannerState,
    suffix: str = "",
    lengths: list[int] | None = None,
    use_cases: list[dict] | None = None,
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

        def point(
            length: int,
            primitive: str = "choice",
            questions: int = 1,
            options: int = 4,
            *,
            _model=model,
            _strat=strat,
            _gpu=gpu,
            _prec=am.prec,
        ) -> dict:
            best = None
            single = None
            for bs in DATA_BATCH_SIZES:
                result = compute_decision(
                    _model,
                    _strat,
                    bs,
                    length,
                    _gpu,
                    state.mu,
                    state.profiled_non_kv_gb,
                    _prec,
                    state.prefill_efficiency,
                    task_primitive=primitive,
                    questions_per_request=questions,
                    options_per_question=options,
                )
                if result is None:
                    continue
                if single is None:
                    single = result
                if best is None or result.rps > best.rps:
                    best = result
            return {
                "x": length,
                "y": best.rps if best else None,
                "service_ms": single.service_time * 1000 if single else None,
            }

        # The reference curve is one question / four options. The table
        # compares actual request rates, including multi-question documents.
        points = [point(length) for length in lengths or DECISION_LENGTHS]
        by_request = {(p["x"], "choice", 1, 4): p for p in points}
        case_points = []
        for case in use_cases or []:
            request = (
                case["len"],
                case["task_primitive"],
                case["questions_per_request"],
                case["options_per_question"],
            )
            if request not in by_request:
                by_request[request] = point(*request)
            case_points.append(by_request[request])
        datasets.append(
            {
                "label": model.name + suffix,
                "short_label": short_model_name(model.name) + suffix,
                "hardware": _hardware_label(am, gpu),
                "color": model.color,
                "borderColor": model.color,
                "data": points,
                "case_points": case_points,
            }
        )
    return datasets
