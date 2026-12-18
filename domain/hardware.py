"""Domain hardware."""

from __future__ import annotations

from data import (
    GPUS,
    MODELS,
    Model,
    artifact_precision,
    default_artifact_id,
    normalize_gpu_count,
    normalize_precision,
    validate_runtime,
    validate_settings,
)
from data.hardware import MAX_GPU_POOLS, SPARK_FABRICS
from domain.assignments import GpuPool, ModelAssignment, normalize_assignment_spec
from domain.configuration import PlannerState
from domain.identity import _next_uid
from domain.revisions import bumps_revision


@bumps_revision
def add_gpu(state: PlannerState, gpu_type: str, count: int = 8):
    count = normalize_gpu_count(gpu_type, count)
    existing = next((g for g in state.gpus if g.gpu_type == gpu_type), None)
    if existing:
        existing.count = normalize_gpu_count(gpu_type, existing.count + count)
    else:
        if len(state.gpus) >= MAX_GPU_POOLS:
            raise ValueError(f"A scenario may contain at most {MAX_GPU_POOLS} GPU pools.")
        state.gpus.append(
            GpuPool(
                _next_uid(),
                gpu_type,
                count,
                GPUS[gpu_type].default_tco_per_gpu_hour,
            )
        )


@bumps_revision
def remove_gpu(state: PlannerState, gpu_uid: int):
    state.models = [m for m in state.models if m.gpu_uid != gpu_uid]
    state.gpus = [g for g in state.gpus if g.uid != gpu_uid]


@bumps_revision
def change_gpu_qty(state: PlannerState, gpu_uid: int, delta: int) -> list[ModelAssignment]:
    gp = state.find_gpu(gpu_uid)
    if gp is None:
        return []

    changed = []
    new_count = normalize_gpu_count(gp.gpu_type, gp.count + delta, allow_zero=True)
    used = state.used_gpu_for_pool(gpu_uid)
    if new_count < used:
        excess = used - new_count
        for am in reversed(state.models):
            if am.gpu_uid != gpu_uid or excess <= 0:
                continue
            take = min(am.gpu_count, excess)
            am.gpu_count -= take
            excess -= take
            changed.append(am)

    gp.count = new_count
    if new_count == 0:
        state.models = [m for m in state.models if m.gpu_uid != gpu_uid]
        state.gpus = [g for g in state.gpus if g.uid != gpu_uid]
    return changed


@bumps_revision
def add_model_assignment(
    state: PlannerState,
    model_key: str,
    gpu_uid: int,
    gpu_count: int,
    prec: str,
    *,
    configuration: Model | None = None,
    layout: tuple[int, int, int] = (1, 1, 1),
    auto_selected: bool = False,
) -> ModelAssignment:
    model = configuration or MODELS[model_key]
    tp, pp, dp = layout
    am = ModelAssignment(
        _next_uid(),
        model_key,
        gpu_uid,
        gpu_count,
        tp,
        dp,
        prec,
        pp,
        artifact_id=model.selected_artifact_id,
        execution_backend=model.execution_backend,
        kv_precision=model.cache_precision,
        recurrent_precision=model.recurrent_precision,
        serving_runtime=model.serving_runtime,
        runtime_version=model.runtime_version,
    )
    state.models.append(am)
    if not auto_selected:
        state.auto_mode = False
        state.auto_excluded = []
    return am


@bumps_revision
def auto_exclude_model(state: PlannerState, model_uid: int):
    am = state.find_model(model_uid)
    if am is None:
        return
    model_key = am.model_key
    state.models = [m for m in state.models if m.uid != model_uid]
    if model_key in state.auto_excluded:
        return
    state.auto_excluded.append(model_key)


@bumps_revision
def auto_reallow_model(state: PlannerState, model_key: str):
    if model_key not in state.auto_excluded:
        return
    state.auto_excluded = [k for k in state.auto_excluded if k != model_key]


@bumps_revision
def remove_model(state: PlannerState, model_uid: int):
    state.models = [m for m in state.models if m.uid != model_uid]


@bumps_revision
def set_model_prec(state: PlannerState, model_uid: int, prec: str):
    am = state.find_model(model_uid)
    if am is None:
        return
    am.prec = normalize_precision(prec)
    am.artifact_id = default_artifact_id(MODELS[am.model_key], am.prec)
    return am


@bumps_revision
def set_model_artifact(
    state: PlannerState,
    model_uid: int,
    artifact_id: str,
    execution: str = "auto",
    kv: str = "auto",
    recurrent: str = "auto",
    serving_runtime: str = "generic",
    runtime_version: str = "",
):
    am = state.find_model(model_uid)
    if am is None:
        raise ValueError("Model assignment not found.")
    precision = artifact_precision(MODELS[am.model_key], artifact_id)
    validate_settings(execution, kv, recurrent)
    validate_runtime(serving_runtime, runtime_version)
    am.artifact_id = artifact_id
    am.prec = precision
    am.execution_backend = execution
    am.kv_precision = kv
    am.recurrent_precision = recurrent
    am.serving_runtime = serving_runtime
    am.runtime_version = runtime_version
    return am


@bumps_revision
def set_model_key(state: PlannerState, model_uid: int, model_key: str, precision: str):
    """Replace the model on an existing assignment, keeping its pool and GPU count.

    Mirrors the simulation behind the "best model swap" recommendation so applying
    a recommendation reproduces what was scored: same pool, same GPUs, the
    recommended precision and that precision's default artifact.
    """
    am = state.find_model(model_uid)
    if am is None:
        raise ValueError("Model assignment not found.")
    model = MODELS.get(model_key)
    if model is None or model.hidden:
        raise ValueError("Invalid model key.")
    precision = normalize_precision(precision)
    am.model_key = model_key
    am.prec = precision
    am.artifact_id = default_artifact_id(model, precision)
    normalize_assignment_spec(am)
    return am


@bumps_revision
def set_model_gpu_count(state: PlannerState, model_uid: int, count: int):
    am = state.find_model(model_uid)
    if am is None:
        return
    gp = state.find_gpu(am.gpu_uid)
    if gp is None:
        am.gpu_count = 0
        return
    others_used = sum(
        x.gpu_count for x in state.models if x.uid != am.uid and x.gpu_uid == am.gpu_uid
    )
    max_avail = max(0, gp.count - others_used)
    am.gpu_count = min(count, max_avail)
    return am


@bumps_revision
def set_model_gpu_pool(state: PlannerState, model_uid: int, gpu_uid: int):
    am = state.find_model(model_uid)
    if am is None:
        return
    am.gpu_uid = gpu_uid
    others_used = sum(x.gpu_count for x in state.models if x.uid != am.uid and x.gpu_uid == gpu_uid)
    gp = state.find_gpu(gpu_uid)
    max_avail = gp.count - others_used if gp else 0
    am.gpu_count = min(am.gpu_count, max_avail)
    return am


@bumps_revision
def set_gpu_machines(
    state: PlannerState,
    gpu_uid: int,
    gpus_per_machine: int,
    network_gbps: float,
    spark_fabric: str | None = None,
):
    gp = state.find_gpu(gpu_uid)
    if gp is None:
        return
    fabric = gp.spark_fabric if spark_fabric is None else spark_fabric
    if fabric not in SPARK_FABRICS or (gp.gpu_type != "DGX_SPARK" and fabric != "auto"):
        raise ValueError("Invalid DGX Spark network topology.")
    if gp.gpu_type == "DGX_SPARK":
        if gpus_per_machine not in (0, 1) or network_gbps > 200:
            raise ValueError("Each Spark has one GPU and supports up to 200 Gb/s per port.")
        gpus_per_machine = 0
    gp.spark_fabric = fabric
    gp.gpus_per_machine = max(0, min(int(gpus_per_machine), 1024))
    gp.network_gbps_per_gpu = max(0.0, min(float(network_gbps), 3200.0))


@bumps_revision
def set_gpu_cost(state: PlannerState, gpu_uid: int, cost: float):
    gp = state.find_gpu(gpu_uid)
    if gp is None:
        return
    gp.cost_per_gpu_hour = max(0.0, cost)
