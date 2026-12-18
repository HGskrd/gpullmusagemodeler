"""Deterministic family assembly. Validate references before exposing the picker."""

from collections.abc import Container, Mapping
from dataclasses import replace

from .hardware import GPU
from .model_class import Model, _artifact_profile
from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES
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


def packaged_checkpoints(models: dict[str, Model]) -> Profiles:
    """Hub file sizes from pinned trees, reviewed 2026-12-18.

    These releases supply PyTorch or NeMo packages. File size includes
    serialization overhead and cannot establish the in-memory tensor mix.
    """
    profiles: Profiles = {}
    packages = {
        "bge-m3": (
            "pytorch",
            "pytorch_model.bin, colbert_linear.pt, sparse_linear.pt",
            2_271_145_830 + 2_100_674 + 3_516,
        ),
        "nvidia-parakeet-unified-0.6b": ("nemo", "parakeet-unified-en-0.6b.nemo", 2_474_055_680),
        "nvidia-parakeet-realtime-eou-120m": (
            "nemo",
            "parakeet_realtime_eou_120m-v1.nemo",
            460_062_720,
        ),
        "nvidia-multitalker-parakeet-streaming-0.6b": (
            "nemo",
            "multitalker-parakeet-streaming-0.6b-v1.nemo",
            2_489_825_280,
        ),
        "fun-asr-nano-2512": ("pytorch", "model.pt", 1_971_149_431),
    }
    for key, (container, files, size) in packages.items():
        m = models[key]
        source = OPEN_MODEL_ARCHITECTURE_SOURCES[key]
        label = "NeMo" if container == "nemo" else "PyTorch"
        label += " package · estimated BF16 load"
        note = f"Published file bytes for {files}. Serving size uses the nominal parameter count at BF16. Tensor dtypes, loader overhead and repacking are unverified."
        models[key] = replace(
            m,
            native_runtime_weight_bytes=2 * m.total_params,
            native_precision_label=label,
            native_precision_note=note,
        )
        pair, profile = _artifact_profile(
            model_key=key,
            precision_key="bf16",
            label=label,
            source_repo=source.repository.removeprefix("https://huggingface.co/"),
            source_revision=source.revision,
            total_weight_bytes=size,
            compute_precision_shares={"bf16": 1.0},
            quantized=(),
            retained=(files,),
            notes=note,
            quant_algo="Estimated BF16 load",
            kv_cache_format="BF16",
            captured_at="2026-12-18",
            container=container,
            storage_evidence="Published package size including container overhead",
        )
        profiles[pair] = replace(
            profile,
            active_weight_bytes_per_param_override=2.0,
            active_traffic_evidence="Nominal BF16 serving estimate",
        )
    return profiles
