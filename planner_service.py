"""Application services coordinating state mutation, placement, and scenarios."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any, Optional

from application.strategies import set_model_spec as _set_model_spec
from data import MODELS
from domain.configuration import DEFAULT_SCENARIO_PATH, PlannerState
from domain.hardware import change_gpu_qty as _change_gpu_qty
from domain.hardware import set_model_artifact as _set_model_artifact
from domain.hardware import set_model_gpu_count as _set_model_gpu_count
from domain.hardware import set_model_gpu_pool as _set_model_gpu_pool
from domain.hardware import set_model_key as _set_model_key
from domain.hardware import set_model_prec as _set_model_prec
from engine.placement.addition import ModelAddPlan as ModelAddPlan
from engine.placement.addition import no_fit_reason
from engine.placement.addition import plan_model_add as plan_model_add
from engine.placement.expansion import apply_gpu_expansion as apply_gpu_expansion
from engine.placement.resolution import assignment_issue
from engine.placement.strategies import retune_model, retune_models
from scenarios import deserialize_scenario as _deserialize_scenario


def deserialize_scenario(payload: Any) -> tuple[PlannerState, Optional[PlannerState]]:
    state, compare = _deserialize_scenario(payload)
    retune_models(state, preserve_existing=True)
    if compare is not None:
        retune_models(compare, preserve_existing=True)
    return state, compare


def create_default_scenario() -> tuple[PlannerState, Optional[PlannerState]]:
    with DEFAULT_SCENARIO_PATH.open("r", encoding="utf-8") as handle:
        return deserialize_scenario(json.load(handle))


def create_default_state() -> PlannerState:
    state, _compare = create_default_scenario()
    return state


def change_gpu_qty(state: PlannerState, gpu_uid: int, delta: int) -> None:
    for assignment in _change_gpu_qty(state, gpu_uid, delta):
        retune_model(state, assignment)


def add_model(state: PlannerState, model_key: str, *, artifact_id: str = "") -> None:
    if not state.gpus:
        raise ValueError("Add a GPU pool before adding a model.")
    if model_key not in MODELS or MODELS[model_key].hidden:
        raise ValueError("Invalid model key.")
    model = MODELS[model_key]
    plan = plan_model_add(state, model, artifact_id=artifact_id)
    if plan is None:
        raise ValueError(no_fit_reason(state, model, artifact_id))

    plan.apply(state)


def add_models(state: PlannerState, model_keys: list[str]) -> list[str]:
    staged = copy.deepcopy(state)
    existing = {assignment.model_key for assignment in staged.models}
    added = []
    for model_key in model_keys:
        if model_key in existing:
            continue
        add_model(staged, model_key)
        existing.add(model_key)
        added.append(model_key)
    if added:
        state.models = staged.models
        state.auto_mode = staged.auto_mode
        state.auto_excluded = staged.auto_excluded
        state.touch()
    return added


def set_model_prec(state: PlannerState, model_uid: int, precision: str) -> None:
    assignment = _set_model_prec(state, model_uid, precision)
    if assignment is not None:
        retune_model(state, assignment, preserve_existing=True)


def set_model_artifact(
    state: PlannerState,
    model_uid: int,
    artifact_id: str,
    execution: str = "auto",
    kv: str = "auto",
    recurrent: str = "auto",
    serving_runtime: str = "generic",
    runtime_version: str = "",
) -> None:
    assignment = _set_model_artifact(
        state, model_uid, artifact_id, execution, kv, recurrent, serving_runtime, runtime_version
    )
    retune_model(state, assignment, preserve_existing=True)


def set_model_spec(state: PlannerState, model_uid: int, method: str, spec_k: int) -> None:
    previous = state.find_model(model_uid)
    protect_target = (
        previous is not None and method != "off" and not assignment_issue(state, previous)
    )
    assignment = _set_model_spec(state, model_uid, method, spec_k)
    if assignment is not None:
        retune_model(state, assignment, preserve_existing=True)
        if (
            protect_target
            and assignment.spec_method != "off"
            and assignment_issue(state, assignment)
        ):
            # A drafter can fit in memory but consume the last serving slot.
            retune_model(state, assignment)
            if assignment_issue(state, assignment):
                _set_model_spec(state, model_uid, "off", 0)
                retune_model(state, assignment)


def set_model_gpu_count(state: PlannerState, model_uid: int, count: int) -> None:
    assignment = _set_model_gpu_count(state, model_uid, count)
    if assignment is not None:
        retune_model(state, assignment)


def apply_model_swap(state: PlannerState, model_uid: int, model_key: str, precision: str) -> None:
    """Apply a "best model swap" recommendation to the live scenario."""
    assignment = _set_model_key(state, model_uid, model_key, precision)
    retune_model(state, assignment)


def set_model_gpu_pool(state: PlannerState, model_uid: int, gpu_uid: int) -> None:
    assignment = _set_model_gpu_pool(state, model_uid, gpu_uid)
    if assignment is not None:
        retune_model(state, assignment)


def change_artifact(state: PlannerState, uid: int, settings: Mapping[str, str]) -> None:
    """Preserve independent runtime choices when a partial edit changes the checkpoint."""
    am = state.find_model(uid)
    if am is None:
        raise ValueError("Model assignment not found.")

    def setting(key: str, current: str) -> str:
        return settings.get(key, "auto" if current == "legacy" else current)

    set_model_artifact(
        state,
        uid,
        settings.get("artifact_id", ""),
        setting("execution_backend", am.execution_backend),
        setting("kv_precision", am.kv_precision),
        setting("recurrent_precision", am.recurrent_precision),
        settings.get("serving_runtime", am.serving_runtime),
        settings.get("runtime_version", am.runtime_version),
    )


def change_spec_method(state: PlannerState, uid: int, method: str, k: int) -> bool:
    """Return whether serving constraints required falling back to target-only decoding."""
    am = state.find_model(uid)
    if am is not None and method != "off" and k > 0:
        profile = am.model.spec_profile(method)
        if profile and profile.supported_ks and k not in profile.supported_ks:
            if profile.method == am.spec_method:
                raise ValueError(
                    f"k={k} is unsupported for {profile.label}; choose one of {tuple(profile.supported_ks)} or Auto"
                )
            # A method selector submits the old method's k alongside the new selection.
            k = 0
    set_model_spec(state, uid, method, k)
    return am is not None and method != "off" and am.spec_method == "off"
