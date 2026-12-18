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
from engine.inference.memory import (
    compute_memory,
    host_bytes_by_stage,
    peak_host_bytes,
    profiled_non_kv_bytes,
    resident_weights_per_gpu,
    spark_required_bytes,
)
from engine.inference.parallelism import pp_supported, tp_supported
from engine.inference.results import MemoryResult
from engine.inference.runtime import spec_runtime_for
from engine.placement.feasibility import FitIssue, workload_issue
from engine.placement.hosts import host_overflow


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
    if issue := gpu.link_issue(layout.tp, layout.pp):
        return blocked("unsupported", issue)
    if execution.status == "unsupported":
        return blocked("unsupported", execution.note)
    if (
        layout.gpu_count != am.gpu_count
        or layout != ParallelLayout.for_assignment(am, "prefill")
        or not tp_supported(model, layout.tp)
        or not pp_supported(model, layout.pp)
    ):
        if recipe := model.spark_recipe:
            return blocked(
                "no layout",
                f"{recipe.runtime} requires {recipe.tp} × DGX Spark per replica "
                f"with TP{recipe.tp} and one pipeline stage.",
            )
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
        dp=am.prefill_dp,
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
        dp=am.dp,
    )
    if decode_mem is None:
        if recipe := model.spark_recipe:
            required = spark_required_bytes(recipe, state.profiled_non_kv_gb)
            return blocked(
                "doesn't fit",
                f"Each Spark must fit the weights, runtime and a fixed "
                f"{recipe.pool_bytes / 1e9:.2f} GB {recipe.runtime} KV pool under the memory cap. "
                f"Estimated allocation {required / 1e9:.2f} GB per Spark. {recipe.requirements}",
            )
        if model.host_weight_bytes(am.prec):
            stages = host_bytes_by_stage(model, am.prec, am.pp)
            if gpu.unified_memory:
                return blocked(
                    "doesn't fit",
                    "GPU weights, runtime and host tables must fit together in unified memory. "
                    f"One device needs {max(stages) / 1e9:.3f} GB for tables alone.",
                )
            peak = peak_host_bytes(stages, am.tp, am.dp, gpu.node_size)
            if gpu.system_memory_gb is not None and peak > gpu.system_memory_gb * 1e9:
                return blocked(
                    "doesn't fit",
                    f"Host tables need {peak / 1e9:.3f} GB on the busiest machine, "
                    f"which has {gpu.system_memory_gb:g} GB of system RAM.",
                )
        weights = resident_weights_per_gpu(model, am.tp, am.pp, am.prec, spec)
        runtime = profiled_non_kv_bytes(am.tp, state.profiled_non_kv_gb)
        budget = gpu.mem * state.mu
        if weights + runtime > budget:
            return blocked(
                "doesn't fit",
                f"Per GPU, {weights / 1e9:.2f} GB weights + {runtime / 1e9:.2f} GB runtime "
                f"need {(weights + runtime) / 1e9:.2f} GB before KV, "
                f"{(weights + runtime - budget) / 1e9:.2f} GB over the {budget / 1e9:.2f} GB budget. "
                + ("Even 100% is insufficient. " if weights + runtime > gpu.mem else "")
                + "Change weights or allocation.",
            )
        return blocked("doesn't fit", "The runtime or reserved cache exceeds available memory.")
    if model.conditional_memory_on_host and (pool := state.find_gpu(am.gpu_uid)):
        if peak := host_overflow(state, pool, model, am.prec, layout, am.uid):
            return blocked(
                "doesn't fit",
                f"Co-located host tables need {peak / 1e9:.3f} GB on one machine, "
                f"which has {gpu.system_memory_gb} GB of system RAM.",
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
