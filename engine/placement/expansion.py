"""Engine placement expansion."""

from __future__ import annotations

from domain.configuration import PlannerState
from domain.hardware import change_gpu_qty, set_model_gpu_count
from engine.placement.strategies import retune_model


def apply_gpu_expansion(state: PlannerState, model_uid: int, added_gpus: int = 1) -> None:
    """Grow and retune one assignment using the pool's purchase constraints."""
    assignment = state.find_model(model_uid)
    if assignment is None:
        raise ValueError("Model assignment not found.")
    added_gpus = max(1, int(added_gpus))
    target = assignment.gpu_count + added_gpus
    for changed in change_gpu_qty(state, assignment.gpu_uid, added_gpus):
        retune_model(state, changed)
    changed = set_model_gpu_count(state, model_uid, target)
    if changed is not None:
        retune_model(state, changed)
