"""Source-pinned December local releases and workload assumptions."""

from dataclasses import replace

from .model_class import (
    EmbeddingProfile,
    Model,
    RealtimeProfile,
    _artifact_profile,
)
from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES, ModelArchitectureSource
from .models_releases_202610 import RELEASE_MODELS
from .specs import QuantizationProfile

CHECKPOINTS: dict[tuple[str, str], QuantizationProfile] = {}
ARTIFACTS: dict[tuple[str, str], QuantizationProfile] = {}

DECEMBER_MODELS: dict[str, Model] = {}
CAPTURED_AT = "2026-12-09"


def _register(
    model: Model,
    repo: str,
    revision: str,
    size: int,
    counts: dict[str, int],
    note: str,
    storage_evidence: str,
) -> None:
    DECEMBER_MODELS[model.key] = model
    OPEN_MODEL_ARCHITECTURE_SOURCES[model.key] = ModelArchitectureSource(
        f"https://huggingface.co/{repo}", revision, f"Captured {CAPTURED_AT}. {note}"
    )
    pair, profile = _artifact_profile(
        model_key=model.key,
        precision_key=model.native_precision,
        label=model.native_precision_label,
        source_repo=repo,
        source_revision=revision,
        total_weight_bytes=size,
        storage_format_counts=counts,
        compute_precision_shares={"bf16": 1.0},
        quantized=("Block FP8 matrices",) if model.native_precision == "fp8" else (),
        retained=("BF16 tensors",),
        notes=note,
        quant_algo=model.native_precision,
        kv_cache_format="BF16",
        captured_at=CAPTURED_AT,
        storage_evidence=storage_evidence,
    )
    CHECKPOINTS[pair] = profile
    ARTIFACTS[(model.key, profile.artifact_id)] = profile


_LING_NOTE = (
    "December 7 MIT release. Publisher reports 560B total and 25B active. "
    "The FP8 target includes 0.903 GB of vision tensors and excludes the optional "
    "8.212 GB MTP module, which the official recipe disables by default. "
    "The pinned base context is 262,144 tokens. The 1M recipe uses a 4× YaRN "
    "override. KDA state uses the conservative FP32 prior and throughput uses a "
    "BF16 operator roofline. Vision processing and MTP speedup are uncalibrated."
)
_register(
    replace(
        RELEASE_MODELS["ling31-flash-560b-a25b"],
        key="ling32-flash",
        name="Ling 3.2 Flash 560B-A25B",
        total_params=560e9,
        mla_tp_supported=True,
        capabilities_override=frozenset({"tools", "reasoning", "ctx_128k", "images"}),
        attention_label="63 KDA + 9 gated MLA · 262K base context",
        native_precision_label="Official block FP8 target",
        native_precision_note=_LING_NOTE,
        architecture_note=_LING_NOTE,
    ),
    "inclusionAI/Ling-3.2-flash",
    "e3042e5f03c61d012b1574a0956bb03b16f464fc",
    566_444_528_224,
    {"F8_E4M3": 562_489_982_976, "BF16": 1_907_499_120, "F32": 34_886_752},
    _LING_NOTE,
    "Pinned index and all 54 safetensors headers.",
)


for (
    _key,
    _name,
    _revision,
    _params,
    _encoder_params,
    _decoder_params,
    _encoder_layers,
    _encoder_width,
    _decoder_layers,
    _disk_bytes,
) in (
    (
        "cohere-transcribe-2.0",
        "Cohere Transcribe 2",
        "48365bd792a8542f8a833ee468c261106a9dc80d",
        2_147_302_279,
        1_973_692_096,
        152_335_360,
        48,
        1280,
        8,
        4_294_823_566,
    ),
    (
        "cohere-transcribe-2.0-nano",
        "Cohere Transcribe 2 Nano",
        "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
        456_018_823,
        357_849_184,
        84_687_872,
        24,
        768,
        4,
        912_147_414,
    ),
):
    _repo = f"CohereLabs/{_key}"
    _note = (
        f"December 7 Apache-2.0 release. Offline {_encoder_layers}-layer Conformer and "
        f"{_decoder_layers}-layer cross-attentive decoder, with weights for optional "
        f"word alignment resident. The BF16 file is {_disk_bytes:,} bytes on disk. "
        "The processor uses up to 35-second audio chunks, 10 ms mel frames and 8× "
        "subsampling. The chunk roofline uses a 5 text tokens/s workload assumption "
        "and charges decoder cross-attention. Timestamp work and runtime optimizations "
        "require separate calibration."
    )
    _register(
        Model(
            key=_key,
            name=_name,
            cat="Audio",
            color="#0F766E",
            total_params=_params,
            active_params=_params,
            is_moe=False,
            layers=_decoder_layers,
            num_heads=8,
            kv_heads=4,
            head_dim=128,
            is_mla=False,
            hidden_dim=1024,
            max_context_tokens=4096,
            capabilities_override=frozenset(),
            native_precision_label="Official BF16",
            attention_label=f"{_encoder_layers} Conformer + {_decoder_layers} decoder layers",
            architecture_note=_note,
            realtime_profile=RealtimeProfile(
                label="Offline multilingual ASR",
                tokens_per_second=5.0,
                audio_ms_per_token=200.0,
                target_delay_ms=35_000,
                state_tokens=4096,
                source=f"https://huggingface.co/{_repo}/tree/{_revision}",
                note=_note,
                streaming=False,
                audio_chunk_seconds=35.0,
                audio_frame_rate=12.5,
                audio_encoder_params=_encoder_params,
                audio_attention_layers=_encoder_layers,
                audio_attention_heads=8,
                audio_attention_head_dim=_encoder_width // 8,
                decoder_params=_decoder_params,
                cross_attention=True,
            ),
        ),
        _repo,
        _revision,
        _params * 2,
        {"BF16": _params},
        _note,
        "Pinned BF16 tensor payload from safetensors header.",
    )


for (
    _variant,
    _revision,
    _params,
    _layers,
    _hidden,
    _heads,
    _kv_heads,
    _head_dim,
    _score,
) in (
    ("small", "48abe6e4472b90f3f18b82633f2841d0d795e575", 268_098_176, 18, 640, 4, 1, 256, 0.802),
    ("base", "6bacee4d34e870d3ea41680d2e176f46d844e5d4", 596_049_920, 28, 1024, 16, 8, 128, 0.828),
    (
        "large",
        "6a250dfd92e65b379cb2779436cc9793e97b5573",
        4_021_774_336,
        36,
        2560,
        32,
        8,
        128,
        0.845,
    ),
    ("late", "0f8805be19a308db22a7b114f207b59d9706bd60", 594_452_672, 12, 1024, 8, 2, 256, 0.830),
):
    _key = f"specter3-{_variant}"
    _repo = f"allenai/{_key}"
    _late = _variant == "late"
    _limit = 8192 if _late else 32768
    _dim = 128 if _late else _hidden
    _benchmark_sets = 50 if _late else 54
    _note = (
        f"December 8 Ai2 scientific and patent retrieval release. SPECTER-Bench "
        f"ranking nDCG@10 {_score:.3f} over {_benchmark_sets} test sets, a "
        "domain-specific result kept separate from general retrieval routing."
    )
    if _late:
        _note += (
            " One 128-dimensional vector per retained token. The BF16 footprint includes "
            "the separate projection and bundled vision tower. Text capacity uses the "
            "4,096-token query/document defaults and six attention plus six Gated "
            "DeltaNet layers. The index estimate retains every input token as an upper "
            "bound before instruction and punctuation masking."
        )
    else:
        _note += (
            f" Last-token pooling models the full {_dim}-dimensional output. "
            "The card also reports reduced Matryoshka dimensions."
        )
    _register(
        Model(
            key=_key,
            name=f"Ai2 SPECTER3-{_variant}",
            cat="Embeddings",
            color="#26696B",
            total_params=_params,
            active_params=_params,
            is_moe=False,
            layers=_layers,
            num_heads=_heads,
            kv_heads=_kv_heads,
            head_dim=_head_dim,
            is_mla=False,
            hidden_dim=_hidden,
            attention_layers=6 if _late else _layers,
            linear_attention_layers=6 if _late else 0,
            linear_attention_heads=16 if _late else 0,
            linear_attention_head_dim=128 if _late else 0,
            max_context_tokens=_limit,
            capabilities_override=frozenset(),
            native_precision_label="Official BF16",
            architecture_note=_note,
            embedding_profile=EmbeddingProfile(
                label=f"SPECTER3-{_variant}",
                kind="late" if _late else "single",
                output_dim=_dim,
                max_sequence_length=_limit,
                source=f"https://huggingface.co/{_repo}/tree/{_revision}",
                note=_note,
                late_interaction_dim=_dim if _late else 0,
                query_length=4096 if _late else 0,
                document_length=4096 if _late else 0,
                pooling="token vectors (MaxSim)" if _late else "last token",
                causal_attention=not _late,
            ),
        ),
        _repo,
        _revision,
        _params * 2,
        {"BF16": _params},
        _note,
        "Pinned BF16 tensor payload, including the separate late-interaction projection.",
    )
