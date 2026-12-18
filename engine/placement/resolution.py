"""Engine placement resolution."""

from __future__ import annotations

from dataclasses import dataclass

from data import (
    GPU,
)
from deployment import Deployment, ParallelLayout, ResolvedAssignment
from domain.assignments import ModelAssignment
from domain.configuration import PlannerState
from engine.inference.execution import ExecutionResolution, resolve_execution
from engine.inference.memory import compute_memory
from engine.inference.parallelism import tp_supported
from engine.inference.results import MemoryResult
from engine.inference.runtime import spec_runtime_for
from engine.placement.feasibility import FitIssue, workload_issue


@dataclass(frozen=True)
class DeploymentEvaluation:
    """Physical fit is independent of the current workload or chart sweep."""

    layout: ParallelLayout
    execution: ExecutionResolution | None
    prefill_memory: MemoryResult | None
    decode_memory: MemoryResult | None
    physical_issue: FitIssue | None


def evaluate_deployment(
    state: PlannerState, am: ModelAssignment, gpu: GPU | None
) -> DeploymentEvaluation:
    layout = ParallelLayout.for_assignment(am)
    execution = resolve_execution(gpu, am.model, am.prec) if gpu else None

    def blocked(label: str, detail: str):
        return DeploymentEvaluation(layout, execution, None, None, FitIssue(label, detail))

    if not gpu or am.gpu_count <= 0 or execution is None:
        return blocked("not deployed", "Assign free GPUs to this model to see capacity.")
    model = am.model
    if execution.status == "unsupported":
        return blocked("unsupported", execution.note)
    if (
        layout.gpu_count != am.gpu_count
        or layout != ParallelLayout.for_assignment(am, "prefill")
        or not tp_supported(model, layout.tp)
        or not 1 <= layout.pp <= model.pipeline_blocks
    ):
        return blocked(
            "no layout",
            "No compatible shared prefill and decode layout fits this allocation. Change the GPU count or weights.",
        )
    spec = spec_runtime_for(state, am, model)
    prefill_mem = compute_memory(
        model,
        am.prefill_tp,
        am.prefill_pp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        state.prefill_efficiency,
        spec,
    )
    decode_mem = compute_memory(
        model,
        am.tp,
        am.pp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        state.decode_efficiency,
        spec,
    )
    if decode_mem is None:
        if recipe := model.tensorfold:
            return blocked(
                "doesn't fit",
                f"Each Spark must fit the weights, runtime and a fixed "
                f"{recipe.pool_bytes / 1e9:.2f} GB TensorFold KV pool under the memory cap.",
            )
        return blocked(
            "doesn't fit",
            "Resident weights and runtime memory exceed the per-GPU budget. Change the weights, GPU count or memory cap.",
        )
    return DeploymentEvaluation(layout, execution, prefill_mem, decode_mem, None)


def _assignment_memories(state: PlannerState, am: ModelAssignment, gpu: GPU):
    result = evaluate_deployment(state, am, gpu)
    return result.prefill_memory, result.decode_memory


def assignment_issue(
    state: PlannerState, am: ModelAssignment, evaluation: DeploymentEvaluation | None = None
) -> FitIssue | None:
    pool = state.find_gpu(am.gpu_uid)
    result = evaluation or evaluate_deployment(state, am, pool.gpu if pool else None)
    if result.physical_issue:
        return result.physical_issue
    assert pool is not None
    return workload_issue(
        state, am.model, pool.gpu, am.prec, result.layout, spec_runtime_for(state, am, am.model)
    )


def get_deployed(state: PlannerState, phase: str = "decode") -> list[ResolvedAssignment]:
    return list(resolve_deployment(state).for_phase(phase))


def resolve_deployment(state: PlannerState) -> Deployment:
    prefill = []
    decode = []
    for am in state.models:
        if am.gpu_count <= 0:
            continue
        gp = state.find_gpu(am.gpu_uid)
        if gp is None:
            continue
        prefill_mem, decode_mem = _assignment_memories(state, am, gp.gpu)
        if prefill_mem is not None:
            prefill.append(ResolvedAssignment(am, gp.gpu, "prefill", prefill_mem, decode_mem))
        if decode_mem is not None:
            decode.append(ResolvedAssignment(am, gp.gpu, "decode", prefill_mem, decode_mem))
    return Deployment(prefill=tuple(prefill), decode=tuple(decode))
