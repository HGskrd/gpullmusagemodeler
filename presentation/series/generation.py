"""Presentation series generation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Optional

from data import (
    BATCH_SIZES,
    GPU,
    Model,
)
from data.draft_catalog import ACCEPTANCE_NOTES
from deployment import Deployment, ResolvedAssignment
from domain.configuration import PlannerState
from domain.efficiency import EfficiencyParams
from engine.inference.constants import USER_EXP_SWEEP
from engine.inference.decode import choose_spec_decode, compute_decode, spec_decode_candidates
from engine.inference.processing import compute_user_experience, sustained_output
from engine.inference.results import DecodeResult
from engine.inference.runtime import spec_runtime_for
from engine.inference.speculation import SpecRuntime
from engine.inference.sweeps import is_decode_pareto_model, iter_resolved_models
from engine.market.demand import workload_profile
from engine.placement.feasibility import workload_issue
from presentation.cards.drafts import acceptance_source
from presentation.cards.labels import short_spec_label
from presentation.formatting import layout_label
from presentation.series.shared import _hardware_label, _label, _spec_chart_selection, _style

_DecodeAt = Callable[[int], tuple[DecodeResult | None, dict, float]]


def _decode_evaluator(
    state,
    am: ResolvedAssignment,
    model: Model,
    *,
    check_workload: bool,
    efficiency: EfficiencyParams | None = None,
    sustained: bool = False,
    prefill_efficiency: EfficiencyParams | None = None,
) -> tuple[dict, _DecodeAt | None]:
    """Share the exact same workload checks and Auto choices with the target search."""
    fixed, meta = _spec_chart_selection(state, am, model)
    gpu = am.gpu_spec
    eff = efficiency or state.decode_efficiency

    profile = workload_profile(state) if sustained else None

    def decode(users: int, spec: SpecRuntime | None) -> DecodeResult | None:
        if profile:
            return sustained_output(
                model,
                (am.tp, am.pp, am.dp),
                users,
                profile["in_len"],
                profile["out_len"],
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefix_hit_rate,
                prefill_efficiency or state.prefill_efficiency,
                eff,
                spec,
            )
        return compute_decode(
            model,
            am.tp,
            am.pp,
            users,
            am.dp,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.in_dist,
            state.out_dist,
            eff,
            spec,
        )

    if check_workload and workload_issue(state, model, gpu, am.prec, am.layout, fixed):
        return meta, None
    candidates: tuple[SpecRuntime, ...] = ()
    reason = ""
    if meta["spec_auto"]:
        candidates, reason = spec_decode_candidates(
            model, am.spec_method, state.spec_acceptance, am.prec, state.out_dist
        )
        if check_workload:
            candidates = tuple(
                spec
                for spec in candidates
                if not workload_issue(state, model, gpu, am.prec, am.layout, spec)
            )

    def evaluate(users: int) -> tuple[DecodeResult | None, dict, float]:
        result = decode(users, fixed)
        ceiling = result.per_user_tps if result else 0.0
        point = dict(meta)
        active = fixed
        if meta["spec_auto"] and result is not None:
            drafts = [(spec, decode(users, spec)) for spec in candidates]
            for _, draft in drafts:
                if draft:
                    ceiling = max(ceiling, draft.per_user_tps)
            result, selection = choose_spec_decode(users, result, drafts)
            active = selection.runtime if selection.beneficial else None
            point.update(
                spec_k=active.k if active else 0,
                spec_alpha=active.alpha if active else 0.0,
                spec_speedup=round(selection.speedup, 2) if active else 1.0,
                spec_beneficial=selection.beneficial,
                spec_probe_concurrency=users,
                spec_reason=reason or selection.reason,
                spec_candidate_k=selection.selected_k,
                spec_candidate_speedup=round(selection.speedup, 2) if selection.runtime else None,
            )
        elif result is not None:
            if sustained and fixed:
                baseline = decode(users, None)
                if baseline:
                    point["spec_speedup"] = result.per_user_tps / baseline.per_user_tps
            else:
                point["spec_speedup"] = result.spec_speedup
        if active is not None:
            point["spec_alpha_source"] = acceptance_source(active, state.spec_acceptance)[0]
        return result, point, ceiling

    return meta, evaluate


def _decode_curve(
    state,
    am: ResolvedAssignment,
    model: Model,
    batch_sizes: list[int],
    *,
    check_workload: bool = False,
    sustained: bool = False,
) -> tuple[dict, list[tuple[int, DecodeResult | None, dict]]]:
    meta, evaluate = _decode_evaluator(
        state, am, model, check_workload=check_workload, sustained=sustained
    )
    if evaluate is None:
        return meta, []
    points = []
    for users in batch_sizes:
        result, point, _ = evaluate(users)
        points.append((users, result, point))
    return meta, points


def _target_capacity(evaluate: _DecodeAt, target: float) -> int:
    """Largest integer load at which every replica meets the per-user floor."""
    first, _, ceiling = evaluate(1)
    if not first or ceiling < target:
        return 0
    # Each fixed depth (including Off) slows or runs out of slots as the
    # load grows. Their maximum is monotone. Auto itself can jump *up* at
    # its 1% switch, so binary searching Auto could miss a later passing load.
    low, high = 1, first.max_slots
    selected = first
    while low < high:
        mid = (low + high + 1) // 2
        result, _, ceiling = evaluate(mid)
        if result and ceiling >= target:
            low, selected = mid, result
        else:
            high = mid - 1
    # Only the small gap where the fastest eligible option loses the Auto
    # selection needs individual checks. Manual and Off finish immediately.
    while selected.per_user_tps < target:
        low -= 1
        if not low:
            return 0
        result, _, _ = evaluate(low)
        if not result:
            return 0
        selected = result
    return low


def user_target_batches(state, deployment: Deployment, target: float) -> set[int]:
    """Add passing and failing neighbours to the common grid for all lines."""
    loads: set[int] = set()
    for am in deployment.decode:
        if not is_decode_pareto_model(am.model) or am.gpu_spec is None:
            continue
        _, evaluate = _decode_evaluator(state, am, am.model, check_workload=True, sustained=True)
        if evaluate:
            first = evaluate(1)[0]
            if first:
                loads.add(first.max_slots)
            users = _target_capacity(evaluate, target)
            if users:
                loads.update((users, users + 1))
    return loads


def chart_aggregate(
    state,
    batch_sizes: Optional[list[int]] = None,
    panel_suffix: str = "",
    *,
    deployment: Deployment,
) -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""
    batch_sizes = batch_sizes or BATCH_SIZES
    totals = [0] * len(batch_sizes)
    for am in deployment.decode:
        model = am.model
        if not is_decode_pareto_model(model) or am.gpu_spec is None:
            continue
        _, curve = _decode_curve(state, am, model, batch_sizes)
        pts = []
        for i, (bs, result, _) in enumerate(curve):
            if result:
                totals[i] += result.tps
            pts.append({"x": bs, "y": result.tps if result else None})
        datasets.append(
            {
                "label": f"{model.name}{panel_suffix}",
                "data": pts,
                "borderColor": model.color + ("44" if is_b else "77"),
                "borderWidth": 1,
                "borderDash": [4, 2] if is_b else [],
                "fill": False,
                "tension": 0.3,
                "pointRadius": 1.5,
                "spanGaps": False,
            }
        )

    agg = [{"x": bs, "y": total or None} for bs, total in zip(batch_sizes, totals)]
    datasets.insert(
        0,
        {
            "label": f"Node total{panel_suffix}",
            "data": agg,
            "borderColor": "#ddd",
            "backgroundColor": "rgba(255,255,255,0.04)",
            "borderWidth": 2.5,
            "borderDash": [5, 3] if is_b else [],
            "fill": not is_b,
            "tension": 0.3,
            "pointRadius": 2.5,
            "spanGaps": False,
            "_isAggregate": True,
        },
    )

    return datasets


def chart_decode(
    state,
    batch_sizes: Optional[list[int]] = None,
    panel_suffix: str = "",
    *,
    deployment: Deployment,
) -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""
    batch_sizes = batch_sizes or BATCH_SIZES

    for am in deployment.decode:
        model = am.model
        if not is_decode_pareto_model(model):
            continue
        gpu = am.gpu_spec
        if gpu is None:
            continue
        spec_meta, curve = _decode_curve(state, am, model, batch_sizes)
        pts = [
            {"x": bs, "y": result.tps if result else None, **point} for bs, result, point in curve
        ]
        datasets.append(
            {
                "label": _label(am, model, panel_suffix, include_prefill=True, spec_meta=spec_meta),
                "data": pts,
                **spec_meta,
                **_style(model, is_b),
                "fill": not is_b,
            }
        )
    return datasets


def chart_user_experience(state, panel_suffix: str = "") -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""

    for am, gpu in iter_resolved_models(state):
        model = am.model
        if not is_decode_pareto_model(model):
            continue
        points = _user_exp_curve(
            model,
            (am.prefill_tp, am.prefill_pp, am.prefill_dp),
            (am.tp, am.pp, am.dp),
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.in_dist,
            state.out_dist,
            state.prefix_hit_rate,
            state.prefill_efficiency,
            state.decode_efficiency,
            spec_runtime_for(state, am, model),
        )
        datasets.append(
            {
                "label": _label(am, model, panel_suffix, include_prefill=True),
                "hardware": _hardware_label(am, gpu),
                "data": points,
                "borderColor": model.color,
                "borderWidth": 1.5 if is_b else 2,
                "borderDash": [5, 3] if is_b else [],
                "fill": False,
                "tension": 0.3,
                "pointRadius": 3,
                "showLine": True,
                "spanGaps": False,
            }
        )
    return datasets


def chart_pareto(state, panel_suffix: str = "", *, deployment: Deployment) -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""

    for am in deployment.decode:
        model = am.model
        if not is_decode_pareto_model(model):
            continue
        gpu = am.gpu_spec
        if gpu is None:
            continue
        spec_meta, curve = _decode_curve(state, am, model, BATCH_SIZES)
        pts = [
            {"x": result.lat, "y": result.tps, "bs": bs, **point}
            for bs, result, point in curve
            if result
        ]
        if pts:
            datasets.append(
                {
                    "label": _label(am, model, panel_suffix, spec_meta=spec_meta),
                    "hardware": _hardware_label(am, gpu),
                    "data": pts,
                    **spec_meta,
                    "borderColor": model.color,
                    "backgroundColor": model.color + "AA",
                    "borderWidth": 1.5 if is_b else 2,
                    "borderDash": [5, 3] if is_b else [],
                    "showLine": True,
                    "tension": 0.3,
                    "pointRadius": 3.5,
                }
            )
    return datasets


def _user_exp_curve(
    m: Model,
    prefill_strat: tuple[int, int, int],
    decode_strat: tuple[int, int, int],
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    in_dist: list[int],
    out_dist: list[int],
    prefix_hit_rate: float,
    prefill_eff: EfficiencyParams,
    decode_eff: EfficiencyParams,
    spec: Optional[SpecRuntime] = None,
) -> list[dict]:
    points: list[dict] = []
    for users in USER_EXP_SWEEP:
        result = compute_user_experience(
            m,
            prefill_strat,
            decode_strat,
            users,
            g,
            mu,
            profiled_non_kv_gb,
            prec,
            in_dist,
            out_dist,
            prefix_hit_rate,
            prefill_eff,
            decode_eff,
            spec,
        )
        if not result or result.arrival_rps <= 0:
            continue
        point = {
            "x": result.arrival_rps,
            "y": result.response_s,
            "arrival_rps": result.arrival_rps,
            "response_s": result.response_s,
            "inflight": result.inflight,
            "ttft_ms": result.ttft_ms,
            "decode_step_ms": result.decode_step_ms,
        }
        if points and point["arrival_rps"] <= points[-1]["arrival_rps"]:
            continue
        points.append(point)
    return points


def compare_decode_load(
    rows: list[tuple[dict, ResolvedAssignment, PlannerState]], *, sustained: bool = False
) -> None:
    """Compare every visible curve at the largest shared sample, across A and B."""
    if not rows:
        return
    users = min(ds["data"][-1]["x"] for ds, _, _ in rows)
    for ds, am, state in rows:
        eff = state.decode_efficiency
        point = next(p for p in ds["data"] if p["x"] == users)
        rates = [point["total_tps"]]
        for delta in (-0.10, 0.10):
            # Two explicit stress cases. Preserve legacy link coupling and
            # memory capacity. Auto is allowed to reselect at the same load.
            def vary(eff: EfficiencyParams) -> EfficiencyParams:
                return replace(
                    eff,
                    bw_eff=min(1.0, eff.bw_eff * (1 + delta)),
                    comp_eff=min(1.0, eff.comp_eff * (1 + delta)),
                    link_eff=min(1.0, eff.link_eff * (1 + delta)),
                    expert_reuse=min(1.0, max(0.0, eff.expert_reuse + delta / 2)),
                )

            _, evaluate = _decode_evaluator(
                state,
                am,
                am.model,
                check_workload=True,
                efficiency=vary(eff),
                sustained=sustained,
                prefill_efficiency=vary(state.prefill_efficiency),
            )
            if evaluate:
                result, _, _ = evaluate(users)
                if result:
                    rates.append(result.tps)
        ds["comparison"] = dict(
            users=users, total=point["total_tps"], low=min(rates), high=max(rates)
        )
        ds["layout"] = layout_label(am.tp, am.pp, am.dp)


def chart_user_pareto(
    state,
    batch_sizes: Optional[list[int]] = None,
    panel_suffix: str = "",
    *,
    deployment: Deployment,
    sustained: bool = False,
    comparisons: list[tuple[dict, ResolvedAssignment, PlannerState]] | None = None,
) -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""
    batch_sizes = batch_sizes or BATCH_SIZES

    for am in deployment.decode:
        model = am.model
        if not is_decode_pareto_model(model):
            continue
        gpu = am.gpu_spec
        if gpu is None:
            continue
        spec_meta, curve = _decode_curve(
            state, am, model, batch_sizes, check_workload=True, sustained=sustained
        )
        pts = [
            {
                "x": users,
                "y": result.per_user_tps,
                "users": users,
                "total_tps": result.tps,
                "lat": result.lat,
                **point,
            }
            for users, result, point in curve
            if result
        ]
        if pts:
            profile = model.spec_profile(am.spec_method)
            note = (
                ACCEPTANCE_NOTES.get(profile.evidence_url)
                if profile and not state.spec_acceptance
                else None
            )
            mode = "Auto" if spec_meta["spec_auto"] else f"k={am.spec_k}"
            draft = f"{short_spec_label(profile.label, am.spec_method)} {mode}" if profile else ""
            datasets.append(
                {
                    "label": _label(am, model, panel_suffix, spec_meta=spec_meta),
                    # Short name for the label drawn at the line's end.
                    "short_label": (
                        model.name.removesuffix(" 552B + 196B Engram")
                        + " · "
                        + model.spark_recipe.format_label
                        if model.spark_recipe
                        else model.name
                    )
                    + (" (B)" if is_b else ""),
                    **({"sustained": True} if sustained else {}),
                    **({"draft_label": draft} if draft else {}),
                    **({"acceptance_note": note} if note else {}),
                    **(
                        {"stream_limit": model.spark_recipe.streams * am.dp}
                        if model.spark_recipe
                        else {}
                    ),
                    "hardware": _hardware_label(am, gpu),
                    "data": pts,
                    **spec_meta,
                    "borderColor": model.color,
                    "backgroundColor": model.color + "AA",
                    "borderWidth": 1.5 if is_b else 2,
                    "borderDash": [5, 3] if is_b else [],
                    "showLine": True,
                    "tension": 0,
                    "pointRadius": 3.5,
                }
            )
            if comparisons is not None:
                comparisons.append((datasets[-1], am, state))
    return datasets
