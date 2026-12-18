"""Artifact discovery and validated, backwards-compatible deployment choices."""

from dataclasses import replace
from functools import lru_cache

from .asr_artifacts import JAIS_WER, NEMO_IQ4, with_speech_recipe
from .catalog import index_checkpoints
from .deepseek_spark import SPARK_RECIPES
from .local_deployments import (
    LAGUNA_DRAFT,
    LAGUNA_NVFP4,
    LOCAL_RECIPES,
    QWEN_PLE_BYTES,
    QWEN_PLE_PARAMS,
)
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
    # A configured text pack must lose image eligibility even for legacy execution.
    profile = MODEL_ARTIFACT_PROFILES.get((model_key, artifact_id))
    if (
        execution == kv == recurrent == "legacy"
        and serving_runtime == "generic"
        and not runtime_version
        and artifact_id != NEMO_IQ4.artifact_id
        and (precision is None or artifact_id == default_artifact_id(model, precision))
        and not (profile and profile.text_only)
        and (model_key, artifact_id) not in LOCAL_RECIPES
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
    if artifact_id == NEMO_IQ4.artifact_id:
        model = with_speech_recipe(model, NEMO_IQ4.precision_key)
    if artifact_id in JAIS_WER:
        model = replace(
            model, architecture_note=MODEL_ARTIFACT_PROFILES[(model_key, artifact_id)].notes
        )
    if local := LOCAL_RECIPES.get((model_key, artifact_id)):
        # Both Laguna companions have the same six-layer BF16 geometry.
        # Keep the draft identity and recommended depth specific to the target.
        drafts = tuple(
            replace(
                draft,
                label="DFlash · Laguna NVFP4",
                source=LAGUNA_DRAFT,
                evidence_url=LAGUNA_DRAFT,
                downloads_30d=7_037,
                default_k=7,
                note="Matched NVFP4 target. BF16 drafter. Acceptance and speed are uncalibrated.",
            )
            for draft in model.speculative_profiles
            if local is LAGUNA_NVFP4 and draft.method == "dflash"
        )
        model = replace(
            model,
            architecture_note=local.description,
            max_context_tokens=local.context,
            speculative_profiles=drafts,
        )
        if model_key == "qwen38-flash-next":
            model = replace(
                model,
                conditional_memory_params=QWEN_PLE_PARAMS,
                conditional_memory_weight_bytes=QWEN_PLE_BYTES,
                conditional_memory_on_host=bool(local.profile.host_weight_bytes_override),
                conditional_memory_lookup_bytes_per_token=2560 * 9 / 16,
            )
    if recipe := SPARK_RECIPES.get((model_key, artifact_id)):
        layout = model.shared_sparse_attention
        if layout is not None and recipe.cache_precision in {"fp8", "q5"}:
            # Read proxy for FP8 MLA: 448 FP8 + 64 BF16 RoPE + 8 scale bytes,
            # and 128 FP8 + 4 scale bytes for index keys. Use the same
            # conservative read proxy for Q5. Capacity uses the actual pool.
            layout = replace(layout, main_bytes_per_row=584, index_bytes_per_row=132)
        model = replace(
            model,
            attention_label=("CED / CSA2 · " if layout else "") + recipe.profile.kv_cache_format,
            max_context_tokens=min(recipe.context, model.max_context_tokens),
            max_output_tokens=recipe.max_output or model.max_output_tokens,
            moe_routed_experts=recipe.routed_experts or model.moe_routed_experts,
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
        recipe = SPARK_RECIPES.get((base.key, profile.artifact_id))
        notes = recipe.description if recipe else profile.notes
        options.append(
            {
                "key": profile.artifact_id,
                "precision": profile.precision_key,
                "label": f"Native · {base.native_precision_display}"
                if is_native
                else f"{profile.label} · artifact",
                "description": f"{profile.source_repo}@{profile.source_revision[:12]}. {notes}",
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
        # An alternative using a compatibility slot (EXL3, GGUF, etc.) must
        # leave the same generic choices exposed here and in quick add.
        if prec == base.native_precision_key or (base.key, prec) in MODEL_QUANTIZATION_PROFILES:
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
