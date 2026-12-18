"""Engine placement strategies."""

from __future__ import annotations

from dataclasses import replace

from data import (
    GPU,
    Model,
)
from domain.assignments import ModelAssignment
from domain.configuration import PlannerState
from engine.inference.memory import compute_memory
from engine.inference.runtime import required_spec_runtime, spec_runtime_for
from engine.inference.speculation import SpecRuntime
from engine.inference.strategies import default_strategy, valid_strategies
from engine.placement.feasibility import (
    Layout,
    _sample_performance,
    probe_batch_sizes,
    workload_issue,
)


def _choose_strategy(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    candidates: list[Layout],
    spec: SpecRuntime | None = None,
    phase: str = "decode",
    assignment: ModelAssignment | None = None,
) -> Layout:
    if len(candidates) == 1:
        return candidates[0]

    def score(layout: Layout) -> tuple:
        tp, pp, dp = layout
        runtime = spec
        if (
            assignment
            and model.hybrid_moe
            and assignment.spec_method == "mtp"
            and assignment.spec_k == 0
        ):
            runtime = spec_runtime_for(state, replace(assignment, tp=tp, pp=pp, dp=dp), model)
        peak = max(
            (
                metric
                for bs in probe_batch_sizes(dp)
                if (
                    metric := _sample_performance(
                        state, model, gpu, prec, layout, bs, runtime, phase
                    )
                )
                is not None
            ),
            default=None,
        )
        mem = compute_memory(
            model,
            tp,
            pp,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.prefill_efficiency if phase == "prefill" else state.decode_efficiency,
            runtime,
            dp=dp,
        )
        return (
            workload_issue(state, model, gpu, prec, layout, runtime) is None,
            peak is not None,
            peak,
            tp <= gpu.node_size,
            min(tp, gpu.node_size),
            dp,
            -pp,
            mem.kv_budget if mem else 0.0,
        )

    return max(candidates, key=score)


def preferred_strategy(state: PlannerState, am: ModelAssignment, gpu: GPU, phase: str) -> Layout:
    model = am.model
    spec = required_spec_runtime(state, am, model, am.prec)
    candidates = valid_strategies(
        model, am.gpu_count, gpu, state.mu, state.profiled_non_kv_gb, am.prec, spec
    )
    if not candidates:
        return default_strategy(
            model, am.gpu_count, gpu, state.mu, state.profiled_non_kv_gb, am.prec, spec
        )
    return _choose_strategy(state, model, gpu, am.prec, candidates, spec, phase, am)


def retune_model(state: PlannerState, am: ModelAssignment, preserve_existing: bool = False):
    if am.gpu_count <= 0:
        am.tp = 1
        am.pp = 1
        am.dp = 1
        am.prefill_tp = 1
        am.prefill_pp = 1
        am.prefill_dp = 1
        return

    gp = state.find_gpu(am.gpu_uid)
    if gp is None:
        return

    model = am.model
    spec = required_spec_runtime(state, am, model, am.prec)
    if model.is_decision_model or getattr(model, "embedding_profile", None) is not None:
        embedding_default = preferred_strategy(state, am, gp.gpu, "prefill")
        if not preserve_existing:
            am.tp, am.pp, am.dp = embedding_default
            am.prefill_tp, am.prefill_pp, am.prefill_dp = embedding_default
            return

        valid = valid_strategies(
            model,
            am.gpu_count,
            gp.gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            spec,
        )
        if (am.prefill_tp, am.prefill_pp, am.prefill_dp) not in valid:
            am.prefill_tp, am.prefill_pp, am.prefill_dp = embedding_default
        am.tp, am.pp, am.dp = am.prefill_tp, am.prefill_pp, am.prefill_dp
        return

    decode_default = preferred_strategy(state, am, gp.gpu, "decode")
    # A ModelAssignment has one physical GPU allocation. Until separate prefill and
    # decode pools are represented explicitly, both phases must share one resident
    # TP/PP/DP layout or the planner would double-count the same GPUs and VRAM.
    prefill_default = decode_default
    if not preserve_existing:
        am.tp, am.pp, am.dp = decode_default
        am.prefill_tp, am.prefill_pp, am.prefill_dp = prefill_default
        return

    decode_valid = valid_strategies(
        model,
        am.gpu_count,
        gp.gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        spec,
    )
    if (am.tp, am.pp, am.dp) not in decode_valid:
        am.tp, am.pp, am.dp = decode_default

    # Prefill shares the decode layout (see above), so one validity set covers both.
    if (am.prefill_tp, am.prefill_pp, am.prefill_dp) not in decode_valid or (
        am.prefill_tp,
        am.prefill_pp,
        am.prefill_dp,
    ) != (am.tp, am.pp, am.dp):
        am.prefill_tp, am.prefill_pp, am.prefill_dp = am.tp, am.pp, am.dp


def retune_models(state: PlannerState, preserve_existing: bool = True):
    before = [
        (am.uid, am.gpu_count, am.tp, am.pp, am.dp, am.prefill_tp, am.prefill_pp, am.prefill_dp)
        for am in state.models
    ]
    for am in state.models:
        if am.gpu_count > 0:
            retune_model(state, am, preserve_existing=preserve_existing)
    after = [
        (am.uid, am.gpu_count, am.tp, am.pp, am.dp, am.prefill_tp, am.prefill_pp, am.prefill_dp)
        for am in state.models
    ]
    if after != before:
        state.touch()
