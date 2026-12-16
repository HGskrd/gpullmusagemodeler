"""Domain workloads."""

from __future__ import annotations

from data import (
    DIST_PRESETS,
    EMBEDDING_DOC_BUCKETS,
    EMBEDDING_DOC_PRESETS,
)
from domain.configuration import PlannerState
from domain.distributions import avg_dist
from domain.revisions import bumps_revision
from domain.settings import normalize_corpo_cloud, normalize_day_shape


@bumps_revision
def set_dist_preset(state: PlannerState, kind: str, preset_key: str):
    if kind == "embedding_doc":
        preset = EMBEDDING_DOC_PRESETS.get(preset_key)
        if not preset:
            return
        state.embedding_doc_dist = list(preset)
        state.embedding_doc_pre = preset_key
        state.task_il = avg_dist(state.embedding_doc_dist, EMBEDDING_DOC_BUCKETS)
        state.task_ol = 0
        return

    distribution = DIST_PRESETS.get(preset_key)
    if not distribution:
        return
    if kind == "in":
        state.in_dist = list(distribution["in"])
        state.in_pre = preset_key
    else:
        state.out_dist = list(distribution["out"])
        state.out_pre = preset_key


@bumps_revision
def set_dist_value(state: PlannerState, kind: str, index: int, value: int):
    value = min(max(int(value), 0), 1_000_000)
    if kind == "embedding_doc":
        if 0 <= index < len(state.embedding_doc_dist):
            state.embedding_doc_dist[index] = value
        state.embedding_doc_pre = ""
        state.task_il = avg_dist(state.embedding_doc_dist, EMBEDDING_DOC_BUCKETS)
        state.task_ol = 0
    elif kind == "in":
        if 0 <= index < len(state.in_dist):
            state.in_dist[index] = value
        state.in_pre = ""
    else:
        if 0 <= index < len(state.out_dist):
            state.out_dist[index] = value
        state.out_pre = ""


@bumps_revision
def set_spec_acceptance(state: PlannerState, value: float):
    state.spec_acceptance = min(max(value, 0.0), 0.99)


@bumps_revision
def set_projection_choice(state: PlannerState, key: str, value: str):
    if key == "projection_day_shape":
        state.projection_day_shape = normalize_day_shape(value)
    elif key == "corpo_cloud":
        state.corpo_cloud = normalize_corpo_cloud(value)


@bumps_revision
def set_projection_toggle(state: PlannerState, key: str, value: bool):
    if key == "projection_include_latent":
        state.projection_include_latent = bool(value)
