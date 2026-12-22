"""Presentation chart payload."""

from data.use_case_modalities import model_workload_kind
from domain.configuration import PlannerState
from domain.settings import CHART_MODES
from engine.inference.sweeps import get_decode_bs, get_processing_pareto_bs, get_realtime_bs
from engine.placement.resolution import assignment_issue, resolve_deployment
from presentation.capacity_only import capacity_without_quality
from presentation.model_cards import get_model_infos
from presentation.series.caching import chart_prompt_caching
from presentation.series.decision import (
    DECISION_LENGTHS,
    chart_decision_latency,
    decision_use_cases,
)
from presentation.series.embedding import chart_embedding_quality, embedding_quality_axis_range
from presentation.series.generation import (
    chart_user_pareto,
    compare_decode_load,
    user_target_batches,
)
from presentation.series.processing import chart_processing_pareto
from presentation.series.speech import chart_asr_quality, chart_realtime_capacity


def _annotate_chart_spec(state: PlannerState, datasets: list[dict]) -> list[dict]:
    """Attach backend-derived speculative assumptions for chart tooltips.

    Processing Pareto aggregates deployed models, so its disclosure
    summarizes every enabled drafter at the deployment operating point.
    """
    if not any(
        am.gpu_count > 0 and am.spec_method and am.spec_method != "off" for am in state.models
    ):
        return datasets
    disclosures = []
    for info in get_model_infos(state):
        am = info["am"]
        spec = info.get("spec")
        if am.gpu_count <= 0 or spec is None:
            continue
        k_label = (
            f"Auto→{spec['k']}"
            if am.spec_k == 0 and spec["active"]
            else "Auto→off"
            if am.spec_k == 0
            else str(spec["k"])
        )
        performance = (
            f"{spec['speedup']:.2f}× @ {spec['probe_bs']} users"
            if spec["speedup"] > 0
            else f"no feasible candidate @ {spec['probe_bs']} users"
        )
        disclosures.append(
            f"{info['model'].name}: {spec['profile'].label}, k {k_label}, "
            f"α {spec['alpha'] * 100:.0f}% ({spec['alpha_source']}), "
            f"{performance}"
        )
    disclosure = "; ".join(disclosures)
    if disclosure:
        for dataset in datasets:
            dataset["spec_disclosure"] = disclosure
    return datasets


def _chart_data(
    sa: PlannerState, sb: PlannerState | None, user_target: float | None = None
) -> dict:
    mode = sa.mode
    states = [sa] + ([sb] if sb else [])
    deployments = [resolve_deployment(state) for state in states]

    if mode == "processingpareto":
        batch_sizes = get_processing_pareto_bs(states)
        datasets = _annotate_chart_spec(sa, chart_processing_pareto(sa, batch_sizes))
        if sb:
            datasets += _annotate_chart_spec(sb, chart_processing_pareto(sb, batch_sizes, " (B)"))
        return {"type": "line", "datasets": datasets, "mode": mode, "x_max": batch_sizes[-1]}

    if mode == "caching":
        payload = chart_prompt_caching(sa)
        if sb:
            payload_b = chart_prompt_caching(sb, " (B)")
            payload["datasets"] += payload_b["datasets"]
        return {"type": "line", "mode": mode, **payload}

    if mode == "decision":
        use_cases = decision_use_cases(sa)
        lengths = sorted(set(DECISION_LENGTHS) | {u["len"] for u in use_cases})
        datasets = chart_decision_latency(sa, lengths=lengths, use_cases=use_cases)
        if sb:
            datasets += chart_decision_latency(sb, " (B)", lengths, use_cases)
        return {"type": "line", "datasets": datasets, "mode": mode, "use_cases": use_cases}

    if mode == "asrquality":
        datasets = chart_asr_quality(sa)
        capacity = capacity_without_quality(sa, mode)
        if sb:
            datasets += chart_asr_quality(sb, " (B)")
            capacity += capacity_without_quality(sb, mode, " (B)")
        return {
            "type": "scatter",
            "datasets": datasets,
            "mode": mode,
            **({"capacity_only": capacity} if capacity else {}),
        }

    if mode == "realtime":
        batch_sizes = get_realtime_bs(states, deployments=deployments)
        datasets = chart_realtime_capacity(sa, batch_sizes)
        if sb:
            datasets += chart_realtime_capacity(sb, batch_sizes, " (B)")
        return {"type": "line", "datasets": datasets, "mode": mode, "x_max": batch_sizes[-1]}

    if mode == "embedquality":
        datasets = chart_embedding_quality(sa)
        capacity = capacity_without_quality(sa, mode)
        if sb:
            datasets += chart_embedding_quality(sb, " (B)")
            capacity += capacity_without_quality(sb, mode, " (B)")
        return {
            "type": "scatter",
            "datasets": datasets,
            "mode": mode,
            **embedding_quality_axis_range(datasets),
            **({"capacity_only": capacity} if capacity else {}),
        }

    batch_sizes = get_decode_bs(states, deployments=deployments)
    if user_target is not None:
        # Sample each boundary on every line (including B) so the straight
        # segments and axis hover always compare the same concurrency.
        loads = set(batch_sizes)
        for state, deployment in zip(states, deployments):
            loads.update(user_target_batches(state, deployment, user_target))
        batch_sizes = sorted(loads)
    # Decode points already carry the choice at their own load. A fleet-wide
    # disclosure from the deployment probe would mislabel Off and Auto rows.
    comparisons: list = []
    datasets = chart_user_pareto(
        sa,
        batch_sizes,
        deployment=deployments[0],
        comparisons=comparisons,
        sustained=user_target is not None,
    )
    if sb:
        datasets += chart_user_pareto(
            sb,
            batch_sizes,
            " (B)",
            deployment=deployments[1],
            comparisons=comparisons,
            sustained=user_target is not None,
        )
    compare_decode_load(comparisons, sustained=user_target is not None)
    return {"type": "line", "datasets": datasets, "mode": mode, "x_max": batch_sizes[-1]}


def _build_chart_payload(
    sa: PlannerState, sb: PlannerState | None, *, user_target: float | None = None
) -> dict:
    payload = _chart_data(sa, sb, user_target)
    if user_target is not None and sa.mode in ("userpareto", "usercapacity"):
        payload["user_target"] = user_target
    kind = (
        CHART_MODES[sa.mode].workload
        if sa.mode in CHART_MODES
        else ("asr" if sa.mode == "realtime" else "llm")
    )
    modes = {
        CHART_MODES[key].workload: CHART_MODES[key].label
        for key in ("userpareto", "embedquality", "asrquality", "decision")
    }
    notices = []
    for panel, state in (("A", sa), ("B", sb)):
        if state is None or not state.models:
            continue
        prefix = f"{panel} · " if sb else ""
        matches = [am for am in state.models if model_workload_kind(am.model) == kind]
        if not matches:
            choices = sorted({modes[model_workload_kind(am.model)] for am in state.models})
            notices.append(f"{prefix}For the selected models, switch to {' or '.join(choices)}.")
        for index, am in enumerate(state.models, 1):
            if model_workload_kind(am.model) != kind:
                continue
            issue = assignment_issue(state, am)
            # Sweep charts can still have points at other lengths or hit rates.
            if issue:
                if sum(other.model_key == am.model_key for other in matches) > 1:
                    if issue.label == "not deployed":
                        notices.append(
                            f"{prefix}{am.model.name} · assignment {index} has no GPU and is excluded from this chart."
                        )
                        continue
                    name = f"{am.model.name} · assignment {index}"
                else:
                    name = am.model.name
                notices.append(
                    f"{prefix}{name} · {issue.label} at current settings. {issue.detail}"
                )
    if notices:
        payload["notices"] = notices
    return payload
