"""Compatibility-preserving assembly of model-family catalogs."""

from dataclasses import replace

from .asr_artifacts import CHECKPOINTS as SPEECH_ARTIFACTS
from .asr_support import (
    GEMMA_4_12B_ASR_PROFILE,
    GEMMA_4_E2B_ASR_PROFILE,
    GEMMA_4_E4B_ASR_PROFILE,
    INKLING_ASR_PROFILE,
    INKLING_SMALL_ASR_PROFILE,
)
from .catalog import collect_models, index_checkpoints, packaged_checkpoints, validate_catalog
from .decision_artifacts import ARTIFACTS as DECISION_ARTIFACTS
from .decision_artifacts import CHECKPOINTS as DECISION_CONVERSIONS
from .draft_catalog import reviewed_profiles
from .hardware import GPUS
from .local_deployments import LAGUNA_NVFP4, LOCAL_RECIPES
from .model_archive import ARCHIVED_MODELS
from .model_class import MODEL_ARTIFACT_PROFILES, MODEL_QUANTIZATION_PROFILES, Model
from .models_asr import ASR_MODELS
from .models_asr import CHECKPOINTS as ASR_CHECKPOINTS
from .models_decision import CHECKPOINTS as DECISION_CHECKPOINTS
from .models_decision import DECISION_MODELS
from .models_embedding import CHECKPOINTS as EMBEDDING_CHECKPOINTS
from .models_embedding import EMBEDDING_MODELS
from .models_lfm3 import CHECKPOINTS as LFM3_CHECKPOINTS
from .models_lfm3 import LFM3_MODELS
from .models_releases_202610 import CHECKPOINTS as RELEASES_202610_CHECKPOINTS
from .models_releases_202610 import RELEASE_MODELS
from .models_releases_202611 import ARTIFACTS as RELEASES_202611_ARTIFACTS
from .models_releases_202611 import CHECKPOINTS as RELEASES_202611_CHECKPOINTS
from .models_releases_202611 import NOVEMBER_MODELS
from .models_releases_202612 import ARTIFACTS as RELEASES_202612_ARTIFACTS
from .models_releases_202612 import CHECKPOINTS as RELEASES_202612_CHECKPOINTS
from .models_releases_202612 import DECEMBER_MODELS
from .models_startlux import CHECKPOINTS as STARTLUX_CHECKPOINTS
from .models_startlux import STARTLUX_MODELS
from .models_text import TEXT_MODELS
from .text_checkpoints import text_checkpoints
from .text_geometry import with_text_geometry

# November revises these existing architectures in place, retaining scenario keys.
_NOVEMBER_REVISIONS = {"ge2", "ge4", "g12", "q08", "q2", "q4", "q9", "qwen38-27b"}
if _NOVEMBER_REVISIONS != TEXT_MODELS.keys() & NOVEMBER_MODELS.keys():
    raise ValueError("Unexpected overlap between November and base text models")
_INITIAL_MODELS = collect_models(
    ARCHIVED_MODELS,
    EMBEDDING_MODELS,
    {k: v for k, v in TEXT_MODELS.items() if k not in _NOVEMBER_REVISIONS},
    ASR_MODELS,
    DECISION_MODELS,
    LFM3_MODELS,
    RELEASE_MODELS,
    NOVEMBER_MODELS,
    DECEMBER_MODELS,
    STARTLUX_MODELS,
)
index_checkpoints(
    MODEL_QUANTIZATION_PROFILES,
    MODEL_ARTIFACT_PROFILES,
    (
        packaged_checkpoints(_INITIAL_MODELS),
        ASR_CHECKPOINTS,
        SPEECH_ARTIFACTS,
        {("laguna-s-2-1", "nvfp4"): LAGUNA_NVFP4.profile},
        DECISION_CHECKPOINTS,
        DECISION_CONVERSIONS,
        EMBEDDING_CHECKPOINTS,
        LFM3_CHECKPOINTS,
        RELEASES_202610_CHECKPOINTS,
        RELEASES_202611_CHECKPOINTS,
        RELEASES_202612_CHECKPOINTS,
        STARTLUX_CHECKPOINTS,
    ),
    (
        DECISION_ARTIFACTS,
        {key: recipe.profile for key, recipe in LOCAL_RECIPES.items()},
        RELEASES_202611_ARTIFACTS,
        RELEASES_202612_ARTIFACTS,
    ),
)
MODEL_ORDER: tuple[str, ...] = (
    *STARTLUX_MODELS,
    "d1-2b",
    "d1-omni-2b",
    "d1-3b",
    "d1-omni-600m",
    "pplx-decider-v1.1-27b",
    "pplx-decider-v1.2",
    "pplx-decider-v1.3",
    "pplx-decider-flash-v1.2",
    "pplx-decider-flash-v1.3",
    "clef",
    "clef-flash",
    "mapika-decider-2b",
    "mapika-decider-4b",
    "mapika-decider-35b-a3b",
    "kev-27b",
    "intern-decision-0.8b",
    "intern-decision-2b",
    "intern-decision-4b",
    "meta-encoder-v1",
    "nvidia-nemotron-3-embed-8b",
    "nvidia-nemotron-3-embed-1b",
    "denseon",
    "lateon",
    "bge-m3",
    "mxbai-embed-large-v1",
    "mxbai-embed-2d-large-v1",
    "mxbai-embed-xsmall-v1",
    "deepset-mxbai-embed-de-large-v1",
    "mxbai-edge-colbert-v0-17m",
    "mxbai-edge-colbert-v0-32m",
    "modernbert-embed-base",
    "specter3-small",
    "specter3-base",
    "specter3-large",
    "specter3-late",
    "kalm-mini-it-v15",
    "pplx-embed-v1-0.6b",
    "pplx-embed-v1-4b",
    "pplx-embed-v2-context-0.6b",
    "pplx-embed-v2-context-9b",
    "pplx-embed-v1-late-0.6b",
    "cohere-embed-v4-0",
    "l8",
    "llama33-70b",
    "ge2",
    "ge4",
    "g12",
    "g26",
    "g31",
    "lfm3-1.7b",
    "lfm3-1.7b-base",
    "lfm3-vl-2b",
    "lfm3-audio-2b",
    "lfm3-omni-2b",
    "lfm2.5-350m",
    "lfm2.5-1.2b-instruct",
    "lfm2.5-1.2b-thinking",
    "lfm2.5-2.6b",
    "lfm2.5-8b-a1b",
    "lfm2.5-vl-3b",
    "lfm2-700m",
    "lfm2-24b-a2b",
    "rwkv7-g1d-01b",
    "rwkv7-g1d-04b",
    "rwkv7-g1f-15b",
    "rwkv7-g1f-29b",
    "rwkv7-g1g-72b",
    "rwkv7-g1g-133b",
    "q08",
    "q2",
    "q4",
    "q9",
    "q35",
    "qwen38-27b",
    "qwen38-flash-next",
    "qwen38-2.4t-a95b",
    "qwen4-35b-a3b",
    "amazon-ergo",
    "minicpm5-15b-a2.5b",
    "muse-glimmer-30b",
    "hy4",
    "hy4-flash",
    "hy4-preview",
    "ling32-air",
    "ling32-flash",
    "glm45a",
    "glm45",
    "glm46",
    "glm47",
    "glm47f",
    "glm53",
    "glm53f",
    "kimi-k3",
    "kimi-k3.1-pro",
    "kimi-linear-48b",
    "inkling",
    "inkling-small-preview",
    "inkling-2-small",
    "inkling-2-mini",
    "command-a-plus-05-2026",
    "command-r7b-12-2024",
    "north-mini-code-1-0",
    "tiny-aya-global",
    "tiny-aya-earth",
    "tiny-aya-fire",
    "tiny-aya-water",
    "minimax3",
    "nem3s",
    "nemotron35-lightning",
    "nem3no",
    "deepseek-v4.1-flash-1214",
    "deepseek-v4.1-flash",
    "deepseek-v4-pro",
    "deepseek-v4-flash",
    "mi7",
    "mx87",
    "cs22",
    "voxtral-realtime-mini-4b",
    "mimo-v2.5-asr",
    "microsoft-vibevoice-asr-streaming-1.5b",
    "microsoft-vibevoice-asr-streaming-7b",
    "nvidia-nemotron-speech-streaming-0.6b",
    "nvidia-nemotron-3.5-asr-streaming-0.6b",
    "nvidia-parakeet-unified-0.6b",
    "nvidia-parakeet-realtime-eou-120m",
    "nvidia-multitalker-parakeet-streaming-0.6b",
    "kyutai-stt-1b-en-fr",
    "kyutai-stt-2.6b-en",
    "moonshine-streaming-tiny",
    "moonshine-streaming-small",
    "moonshine-streaming-medium",
    "fun-asr-nano-2512",
    "granite-4.0-1b-speech",
    "granite-speech-5.0-470m-turboctc",
    "sov-transcribe-1",
    "nvidia-nemotron-3.5-transcribe-30b-a4b",
    "cohere-transcribe-03-2026",
    "cohere-transcribe-2.0",
    "cohere-transcribe-2.0-nano",
    "nvidia-parakeet-tdt-0.6b-v3",
    "ms32",
    "mm31",
    "mistral-medium-3.5",
    "ms4",
    "ml3",
    "mistral-large-4",
    "mistral-5-flash",
    "mistral-5-nano",
    "granite42-3b",
    "granite42-8b",
    "granite42-30b",
    "n3",
    "n8",
    "n14",
    "dv24",
    "dv123",
    "zaya1-8b",
    "zaya1-74b-preview",
    "laguna-m1",
    "laguna-xs-2-1",
    "laguna-s-2-1",
    "mimo-v2.5-pro",
    "mimo-v2.5",
    "cr13",
    "beam-1.0-501b-a23b",
    "mimo-v2.6-flash-rl",
    "mimo-v2.6-pro-rl",
    "mimo-v2.6-distill-qwen-9b",
    "ternary-bonsai-2-2b",
    "ternary-bonsai-2-4b",
    "ternary-bonsai-2-9b",
    "ternary-bonsai-2-27b",
    "ternary-bonsai-2.5-27b",
    "lfm2.5-24b-a2b",
    "mellum2.1-12b-a2.5b-thinking",
    "hy-memory-30b-a3b",
    "nemotron35-super-vl",
    "nemotron35-bolt-74b",
    "nemotron35-bolt-e2b",
    "muse-spark-open-816b-a42b",
    "pplx-embed-v2-late-0.6b",
    "pplx-embed-v2-late-9b",
    "embeddinggemma-2",
    "jais-asr",
)
MODEL_ORDER += tuple(RELEASE_MODELS)
MODELS: dict[str, Model] = {key: with_text_geometry(_INITIAL_MODELS[key]) for key in MODEL_ORDER}

# Dedicated ASR variants intentionally follow the base model catalog. Keep this
# tuple in step with the MODELS.update() block below; the checks at the end of
# the module enforce it.
DERIVED_ASR_ORDER = (
    "inkling-asr",
    "inkling-small-asr",
    "gemma-4-e2b-asr",
    "gemma-4-e4b-asr",
    "gemma-4-12b-unified-asr",
)

MODELS.update(
    {
        "inkling-asr": replace(
            MODELS["inkling"],
            key="inkling-asr",
            total_params=952_377_623_626,
            moe_routed_experts=256,
            moe_active_experts=6,
            moe_shared_experts=2,
            native_precision_label="BF16 + FP32 auxiliary tensors",
            name="Inkling 975B-A41B ASR",
            cat="Audio",
            capabilities_override=frozenset(),
            realtime_profile=INKLING_ASR_PROFILE,
            speculative_profiles=(),
        ),
        "inkling-small-asr": replace(
            MODELS["inkling-small-preview"],
            key="inkling-small-asr",
            total_params=265_956_439_090,
            moe_routed_experts=256,
            moe_active_experts=6,
            moe_shared_experts=2,
            native_precision_label="BF16 + FP32 auxiliary tensors",
            name="Inkling-Small 276B-A12B ASR",
            cat="Audio",
            capabilities_override=frozenset(),
            realtime_profile=INKLING_SMALL_ASR_PROFILE,
            speculative_profiles=(),
        ),
        "gemma-4-e2b-asr": replace(
            MODELS["ge2"],
            key="gemma-4-e2b-asr",
            name="Gemma 4 E2B ASR",
            cat="Audio",
            capabilities_override=frozenset(),
            realtime_profile=GEMMA_4_E2B_ASR_PROFILE,
            speculative_profiles=(),
        ),
        "gemma-4-e4b-asr": replace(
            MODELS["ge4"],
            key="gemma-4-e4b-asr",
            name="Gemma 4 E4B ASR",
            cat="Audio",
            capabilities_override=frozenset(),
            realtime_profile=GEMMA_4_E4B_ASR_PROFILE,
            speculative_profiles=(),
        ),
        "gemma-4-12b-unified-asr": replace(
            MODELS["g12"],
            key="gemma-4-12b-unified-asr",
            total_params=11_959_730_224,
            active_params=11_959_730_224,
            name="Gemma 4 12B Unified ASR",
            cat="Audio",
            capabilities_override=frozenset(),
            realtime_profile=GEMMA_4_12B_ASR_PROFILE,
            speculative_profiles=(),
        ),
    }
)

for _alias, _parent in (("gemma-4-e2b-asr", "ge2"), ("gemma-4-e4b-asr", "ge4")):
    for (_model_key, _precision), _profile in tuple(MODEL_QUANTIZATION_PROFILES.items()):
        if _model_key == _parent:
            MODEL_QUANTIZATION_PROFILES[(_alias, _precision)] = _profile
            MODEL_ARTIFACT_PROFILES[(_alias, _profile.artifact_id)] = _profile

_TEXT_CHECKPOINTS = text_checkpoints(MODELS)
# Old scenarios stored unpinned "native:<precision>" IDs. Only these newly
# pinned slots migrate, preserving any explicit conversion or revision.
LEGACY_TEXT_NATIVE_PRECISIONS = {
    key: _INITIAL_MODELS[key].native_precision_key for key, _ in _TEXT_CHECKPOINTS
}
index_checkpoints(MODEL_QUANTIZATION_PROFILES, MODEL_ARTIFACT_PROFILES, (_TEXT_CHECKPOINTS,), ())

# Keep explicit historical assignments loadable without offering the
# unavailable revision for new placements or substituting a different pin.
_old_bolt = replace(
    MODEL_QUANTIZATION_PROFILES["nemotron35-bolt-e4b", "bf16"],
    label="Historical BF16 (unverified)",
    source_revision="49843eed8db1f1c616c47af75cfd36e07aec0667",
    captured_at="2026-10-27",
    source_kind="historical",
    storage_evidence="Historical estimate. The original revision is unavailable.",
    notes="The historical pin could not be retrieved on 2026-12-18. Its recorded footprint matches the current release, but tensor equivalence is unverified.",
)
MODEL_ARTIFACT_PROFILES["nemotron35-bolt-e4b", _old_bolt.artifact_id] = _old_bolt
_old_bolt_q4 = replace(
    MODEL_QUANTIZATION_PROFILES["nemotron35-bolt-e4b", "mxfp4"],
    label="Historical Q4_K_M text GGUF (unverified)",
    source_revision="1db54d5b12533ff1bcaa8e42cf4c667988a1f1be",
    captured_at="2026-10-27",
    source_kind="historical",
    total_weight_bytes_override=6_180_446_208,
    storage_evidence="Historical estimate. The original GGUF revision is unavailable.",
    notes="Unavailable on 2026-12-18. Preserves the recorded text file size, 416 bytes below the replacement. Tensor equivalence is unverified.",
)
MODEL_ARTIFACT_PROFILES["nemotron35-bolt-e4b", _old_bolt_q4.artifact_id] = _old_bolt_q4

# Attach only to exact targets, after variant creation and the target inventory
# pass. An ASR alias or derivative must never inherit an instruction drafter.
for _key, _model in MODELS.items():
    if (_drafts := reviewed_profiles(_model)) != _model.speculative_profiles:
        MODELS[_key] = replace(_model, speculative_profiles=_drafts)

# Picker retirement preserves catalog keys and geometry for saved scenarios.
# Apply after variants are constructed so successors do not inherit hidden=True.
_HIDDEN_MODEL_KEYS = (
    "lfm2-700m",
    "lfm2-24b-a2b",
    "glm45",
    "glm46",
    "mimo-v2.5",
    "mimo-v2.5-pro",
    "pplx-embed-v1-late-0.6b",
    "lfm3-1.7b-base",
    "rwkv7-g1d-01b",
    "rwkv7-g1d-04b",
    "rwkv7-g1f-15b",
    "rwkv7-g1f-29b",
    "rwkv7-g1g-72b",
    "rwkv7-g1g-133b",
)
for _key in _HIDDEN_MODEL_KEYS:
    MODELS[_key] = replace(MODELS[_key], hidden=True)

# Structural catalog checks. These raise instead of using `assert` so that
# `python -O` cannot strip the catalog's only load-time guard.
#
# They replace a hand-maintained 118-key tuple literal that duplicated
# MODEL_ORDER. That literal could not catch the likeliest mistake — adding an
# entry to a family module and forgetting MODEL_ORDER, which silently kept the
# model out of MODELS without changing tuple(MODELS) at all.
_UNORDERED = tuple(key for key in _INITIAL_MODELS if key not in frozenset(MODEL_ORDER))
if _UNORDERED:
    raise RuntimeError(
        "Model(s) defined in a family module but missing from MODEL_ORDER, so they "
        f"would never reach MODELS or the picker: {_UNORDERED}"
    )

_EXPECTED_ORDER = MODEL_ORDER + DERIVED_ASR_ORDER
if tuple(MODELS) != _EXPECTED_ORDER:
    raise RuntimeError(
        "MODELS iteration order does not match MODEL_ORDER + DERIVED_ASR_ORDER; "
        "a duplicate key or a stray insertion has reordered the catalog."
    )

validate_catalog(MODELS, GPUS, MODEL_ARTIFACT_PROFILES, ARCHIVED_MODELS)
