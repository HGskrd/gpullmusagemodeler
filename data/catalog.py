"""Deterministic family assembly. Validate references before exposing the picker."""

from collections.abc import Container, Mapping

from .hardware import GPU
from .model_class import Model
from .specs import PRECISIONS, QuantizationProfile

Profiles = dict[tuple[str, str], QuantizationProfile]


def collect_models(archived: Container[str], *families: Mapping[str, Model]) -> dict[str, Model]:
    models: dict[str, Model] = {}
    for family in families:
        for key, model in family.items():
            if key in archived:
                continue
            if key in models:
                raise ValueError(f"Duplicate model key: {key}")
            models[key] = model
    return models


def index_checkpoints(
    defaults: Profiles,
    artifacts: Profiles,
    families: tuple[Profiles, ...],
    alternatives: tuple[Profiles, ...],
) -> None:
    """Preserve distinct artifacts even when two checkpoints share a precision."""
    for family in families:
        defaults.update(family)
    for family in alternatives:
        artifacts.update(family)
    for (key, precision), profile in defaults.items():
        if profile.precision_key != precision:
            raise ValueError(f"Checkpoint precision mismatch for {key}: {precision}")
        artifacts.setdefault((key, profile.artifact_id), profile)


def validate_catalog(
    models: Mapping[str, Model],
    hardware: Mapping[str, GPU],
    artifacts: Profiles,
    archived: Container[str],
) -> None:
    for key, model in models.items():
        if (
            model.key != key
            or model.layers <= 0
            or model.hidden_size <= 0
            or model.native_precision_key not in PRECISIONS
        ):
            raise ValueError(f"Invalid model identity, geometry or precision: {key}")
        if sum((model.is_asr_model, model.is_embedding_model, model.is_decision_model)) > 1:
            raise ValueError(f"Ambiguous workload: {key}")
    for (key, artifact_id), profile in artifacts.items():
        if (key not in models and key not in archived) or profile.artifact_id != artifact_id:
            raise ValueError(f"Invalid checkpoint reference: {key}/{artifact_id}")
    for key, gpu in hardware.items():
        if (
            key != gpu.key
            or min(gpu.mem, gpu.bw, gpu.node_size, gpu.min_count, gpu.count_multiple) <= 0
        ):
            raise ValueError(f"Invalid device identity or acquisition unit: {key}")
