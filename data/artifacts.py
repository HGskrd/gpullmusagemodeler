"""Artifact discovery and validated, backwards-compatible deployment choices."""

from dataclasses import replace
from functools import lru_cache

from .catalog import index_checkpoints
from .deepseek_spark import TENSORFOLD_RECIPES
from .model_class import MODEL_ARTIFACT_PROFILES, MODEL_QUANTIZATION_PROFILES, Model
from .models import LEGACY_TEXT_NATIVE_PRECISIONS, MODELS
from .specs import (
    CACHE_PRECISIONS,
    EXECUTION_BACKENDS,
    PRECISION_SPECS,
    PRECISIONS,
    RECURRENT_PRECISIONS,
    SERVING_RUNTIMES,
)

# An explicit module reload may follow a late checkpoint registration.
# Refresh the index without replacing same-precision alternatives.
index_checkpoints(MODEL_QUANTIZATION_PROFILES, MODEL_ARTIFACT_PROFILES, (), ())


def artifact_profiles(model_key: str, selected: str = ""):
    return tuple(
        p
        for (key, artifact_id), p in MODEL_ARTIFACT_PROFILES.items()
        if key == model_key and (p.source_kind != "historical" or artifact_id == selected)
    )


def default_artifact_id(model: Model, prec: str) -> str:
    profile = model.quantization_profile(prec)
    if profile:
        return profile.artifact_id
    return f"native:{prec}" if prec == model.native_precision_key else f"estimate:{prec}"


def saved_artifact_id(model: Model, precision: str, artifact_id: str) -> str:
    """Resolve unpinned native slots from older scenarios while retaining their precision."""
    if not artifact_id:
        return default_artifact_id(model, precision)
    previous = LEGACY_TEXT_NATIVE_PRECISIONS.get(model.key, model.native_precision_key)
    if previous and artifact_id == f"native:{previous}":
        return default_artifact_id(model, previous)
    return artifact_id


def artifact_precision(model: Model, artifact_id: str) -> str:
    profile = MODEL_ARTIFACT_PROFILES.get((model.key, artifact_id))
    if profile:
        return profile.precision_key
    if artifact_id == f"native:{model.native_precision_key}":
        return model.native_precision_key
    if artifact_id.startswith("estimate:") and artifact_id[9:] in PRECISIONS:
        return artifact_id[9:]
    raise ValueError(
        "Unknown artifact for this model; select a catalog artifact or explicit estimate."
    )


def validate_settings(execution: str, kv: str, recurrent: str) -> None:
    if (
        execution not in EXECUTION_BACKENDS
        or kv not in CACHE_PRECISIONS
        or recurrent not in RECURRENT_PRECISIONS
    ):
        raise ValueError("Invalid execution or cache format setting.")


def validate_runtime(runtime: str, version: str) -> None:
    if runtime not in SERVING_RUNTIMES or len(version) > 64 or any(ord(c) < 32 for c in version):
        raise ValueError("Invalid serving runtime or version.")


def configured_model(
    model_key: str,
    artifact_id: str,
    execution: str,
    kv: str,
    recurrent: str,
    serving_runtime: str = "generic",
    runtime_version: str = "",
) -> Model:
    model = MODELS[model_key]
    validate_settings(execution, kv, recurrent)
    validate_runtime(serving_runtime, runtime_version)
    precision = artifact_precision(model, artifact_id) if artifact_id else None
    # Even a legacy precision assignment can request a specific verifier.
    if (
        execution == kv == recurrent == "legacy"
        and serving_runtime == "generic"
        and not runtime_version
        and (precision is None or artifact_id == default_artifact_id(model, precision))
    ):
        return model
    return _configured_model(
        model_key,
        id(model),
        artifact_id,
        execution,
        kv,
        recurrent,
        serving_runtime,
        runtime_version,
    )


@lru_cache(maxsize=4096)
def _configured_model(
    model_key: str,
    catalog_identity: int,
    artifact_id: str,
    execution: str,
    kv: str,
    recurrent: str,
    serving_runtime: str,
    runtime_version: str,
) -> Model:
    # Catalog identity also prevents stale configured copies when tests or a
    # future catalog reload replace an immutable Model at the same key.
    model = MODELS[model_key]
    if recipe := TENSORFOLD_RECIPES.get((model_key, artifact_id)):
        layout = model.shared_sparse_attention
        assert layout is not None
        if recipe.cache_precision == "fp8":
            # Read proxy for FP8 MLA: 448 FP8 + 64 BF16 RoPE + 8 scale bytes,
            # and 128 FP8 + 4 scale bytes for index keys. The replicated pool
            # is budgeted separately from per-query gathers and local scratch.
            layout = replace(layout, main_bytes_per_row=584, index_bytes_per_row=132)
        model = replace(
            model,
            attention_label="CED / CSA2 · " + recipe.profile.kv_cache_format,
            architecture_note=recipe.description,
            shared_sparse_attention=layout,
            speculative_profiles=(),
        )
    return replace(
        model,
        selected_artifact_id=artifact_id,
        execution_backend=execution,
        cache_precision=kv,
        recurrent_precision=recurrent,
        serving_runtime=serving_runtime,
        runtime_version=runtime_version,
    )


def artifact_options(model: Model) -> list[dict]:
    base = MODELS[model.key]
    native = default_artifact_id(base, base.native_precision_key)
    options: list[dict] = []
    profiles = artifact_profiles(base.key, model.selected_artifact_id)
    native_profile = next((p for p in profiles if p.artifact_id == native), None)
    if native_profile is None:
        options.append(
            {
                "key": native,
                "precision": base.native_precision_key,
                "label": f"Hypothetical · {base.native_precision_display}"
                if base.local_capacity_proxy
                else f"Native · {base.native_precision_display}",
                "description": base.native_precision_description,
                "checkpoint_bytes": base.weight_bytes(base.native_precision_key),
                "evidence": "catalog storage estimate",
                "native": True,
            }
        )
    for profile in profiles:
        is_native = profile.artifact_id == native
        options.append(
            {
                "key": profile.artifact_id,
                "precision": profile.precision_key,
                "label": f"Native · {base.native_precision_display}"
                if is_native
                else f"{profile.label} · artifact",
                "description": f"{profile.source_repo}@{profile.source_revision[:12]}. {profile.notes}",
                "checkpoint_bytes": profile.total_weight_bytes,
                "evidence": profile.storage_evidence,
                "evidence_details": {
                    "storage": profile.storage_evidence,
                    "active_traffic": profile.active_traffic_evidence,
                    "compute": profile.compute_evidence,
                    "runtime": profile.runtime_evidence,
                },
                "source": {
                    "repo": profile.source_repo,
                    "revision": profile.source_revision,
                    "captured_at": profile.captured_at,
                },
                "container": profile.container,
                "scheme": {
                    "encoding": profile.format_scheme.encoding,
                    "block_shape": profile.format_scheme.block_shape,
                    "scale_format": profile.format_scheme.scale_format,
                    "zero_point_format": profile.format_scheme.zero_point_format,
                },
                "quantized": profile.quantized,
                "retained": profile.retained,
                "native": is_native,
            }
        )
    # Several native encoders use the BF16 compatibility slot for an FP32
    # or FP16 checkpoint. Make a separate hypothetical BF16 cast selectable.
    if (
        (base.is_embedding_model or base.is_decision_model)
        and native_profile
        and set(native_profile.storage_format_counts) in ({"F32"}, {"F16"})
    ):
        options.append(
            {
                "key": "estimate:bf16",
                "precision": "bf16",
                "label": "BF16 · estimated conversion",
                "description": "Assumes a separate BF16 conversion of all model weights. No converted checkpoint is pinned.",
                "checkpoint_bytes": base.total_params * 2,
                "evidence": "generic estimate",
                "native": False,
            }
        )
    for prec in PRECISIONS:
        if prec == base.native_precision_key or any(p.precision_key == prec for p in profiles):
            continue
        options.append(
            {
                "key": f"estimate:{prec}",
                "precision": prec,
                "label": f"{PRECISION_SPECS[prec].label} · estimated conversion",
                "description": "Generic conversion assumption; no released artifact is pinned.",
                "checkpoint_bytes": base.weight_bytes(prec),
                "evidence": "generic estimate",
                "native": False,
            }
        )
    selected = model.selected_artifact_id
    if selected.startswith("estimate:") and not any(row["key"] == selected for row in options):
        prec = artifact_precision(base, selected)
        options.append(
            {
                "key": selected,
                "precision": prec,
                "label": f"{PRECISION_SPECS[prec].label} · estimated conversion",
                "description": "Explicit generic conversion assumption; not a pinned artifact.",
                "checkpoint_bytes": model.weight_bytes(prec),
                "evidence": "generic estimate",
                "native": False,
            }
        )
    for profile in profiles:
        if sum(p.precision_key == profile.precision_key for p in profiles) > 1:
            row = next(o for o in options if o["key"] == profile.artifact_id)
            row["label"] += f" · {profile.source_repo} @{profile.source_revision[:7]}"
    return sorted(
        options,
        key=lambda row: (
            not row["native"],
            row["key"].startswith("estimate:"),
            -row["checkpoint_bytes"],
            row["key"],
        ),
    )
