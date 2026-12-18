"""Source-pinned December local releases and workload assumptions."""

from dataclasses import replace

from .checkpoints import MODEL_QUANTIZATION_PROFILES
from .deepseek_spark import SPARK_RECIPES
from .hardware import PREVIEW_ASSUMPTIONS
from .hybrid_moe import mistral5_topology
from .model_class import (
    EmbeddingProfile,
    Model,
    RealtimeProfile,
    SpeculativeProfile,
    _artifact_profile,
)
from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES, ModelArchitectureSource
from .models_releases_202610 import LING_TEXT_READ_BYTES, RELEASE_MODELS
from .models_text import TEXT_MODELS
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
    *,
    active_bytes: float = 0,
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
    if active_bytes:
        profile = replace(
            profile,
            active_weight_bytes_per_param_override=active_bytes / model.active_params,
            active_traffic_evidence="FP8 routed matrices and scales, one BF16 input row, no vision reads. Single-position estimate.",
        )
    CHECKPOINTS[pair] = profile
    ARTIFACTS[(model.key, profile.artifact_id)] = profile


# The 1214 text configuration matches 1017, including the two Engram shapes.
# Keep separate identities even though both native indices have the same size.
_flash_key = "deepseek-v4.1-flash-1214"
_flash_repo = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
_flash_revision = "1589ebaad349c28fa53ee02584ff0b48c1728522"
DECEMBER_MODELS[_flash_key] = replace(
    TEXT_MODELS["deepseek-v4.1-flash"],
    key=_flash_key,
    name="DeepSeek V4.1 Flash 1214 552B + 196B Engram",
    speculative_profiles=(),
)
OPEN_MODEL_ARCHITECTURE_SOURCES[_flash_key] = ModelArchitectureSource(
    f"https://huggingface.co/{_flash_repo}",
    _flash_revision,
    "Reviewed 2026-12-18. Official card, config and indexed tensor sizes. "
    "Flash family quality and active traffic proxies. EXL3 uses separate single and paired Spark recipes.",
)
CHECKPOINTS[_flash_key, "mxfp4"] = replace(
    MODEL_QUANTIZATION_PROFILES["deepseek-v4.1-flash", "mxfp4"],
    source_repo=_flash_repo,
    source_revision=_flash_revision,
    captured_at="2026-12-18",
    total_weight_bytes_override=510_286_023_000,
)
ARTIFACTS.update({key: recipe.profile for key, recipe in SPARK_RECIPES.items()})


_MISTRAL5_RUNTIME = (
    "https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/"
    "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
)


def _register_mistral5(
    variant: str,
    repo: str,
    revision: str,
    *,
    total: float,
    active: float,
    hidden: int,
    heads: int,
    sparse: int,
    index_heads: int,
    gdp: int,
    gdp_heads: int,
    moe: int,
    latent: int,
    intermediate: int,
    size: int,
    counts: dict[str, int],
    text_bf16: int,
    text_scales: int,
    mtp_bf16: int,
    mtp_scales: int,
    pattern: str,
    draft_shortcut: bool,
) -> None:
    captured = "2026-12-17"
    key = f"mistral-5-{variant.lower()}"
    # Pinned shard headers separate the text path (including logits), input
    # embeddings, vision, and optional mtp_* tensors. The reference loader drops
    # mtp_* from the target and instantiates them only when MTP is enabled.
    topology = mistral5_topology(
        pattern,
        hidden,
        heads,
        index_heads,
        gdp_heads,
        latent,
        intermediate,
        vision_params=counts["BF16"] - text_bf16 - hidden * 262_144 - mtp_bf16,
        scaled=bool(text_scales),
        draft_shortcut=draft_shortcut,
    )
    trunk = topology.stages(1)[0]
    fraction = 10 / 512
    bf, fp, routed = trunk.matrices(1, fraction)
    prefill_params = bf + fp + routed
    head = hidden * topology.vocab_size
    decode_params = prefill_params + head
    shares = {"mxfp4": routed / decode_params, "bf16": (bf + head) / decode_params}
    if fp:
        shares["fp8"] = fp / decode_params
    text_params = text_bf16 + moe * 512 + routed
    active_bytes = trunk.bytes(1, expert_fraction=fraction) + (head + hidden + 3) * 2
    # 32 BF16 elements and a FP32 scale become 32 MXFP8 values + one E8M0.
    resident = size - (text_scales + mtp_scales) * 35 - topology.draft.bytes(1)
    draft_reads = topology.draft.bytes(1, expert_fraction=fraction) + (head + hidden) * 2
    draft = SpeculativeProfile(
        label="Native MTP",
        method="mtp",
        draft_params=mtp_bf16 + 512 + topology.draft.experts,
        active_params=sum(topology.draft.matrices(1, fraction)) + head,
        weights_in_target=True,
        exact_weight_bytes_by_precision=(("mxfp4", draft_reads),),
        draft_compute_precision="bf16",
        draft_layers=1,
        draft_kv_heads=1,
        draft_head_dim=256,
        draft_kv_bytes=1,
        draft_sparse_top_k=2048,
        draft_index_bytes_per_token=132,
        kv_overhead=0,
        parallel_draft=False,
        default_k=3,
        supported_ks=(3,),
        verify_anchor_positions=1,
        acceptance_alpha=0.637,
        source=_MISTRAL5_RUNTIME,
        note=(
            "The optional MoE block shares the embedding and output head. Draft prefill, "
            "three passes and four GDP verification slots are budgeted. Draft attention "
            "inherits the selected KV format and keeps FP8 index keys. Draft compute uses "
            "a BF16 proxy. Acceptance is a planning assumption for both models "
            "based on an early Nano GB10 result of about 2.3 tokens per cycle including "
            "the target token (https://github.com/benjaminpetit/nemochonk-gb10, "
            "checked 2026-12-18). Flash uses the same unmeasured family proxy."
        ),
    )
    runtime_note = (
        "The reference loader converts scaled BF16 matrices to MXFP8. "
        if text_scales
        else "The reference loader retains the BF16 trunk. "
    )
    note = (
        f"NemoChonk preview. {gdp} GDP, {sparse} sparse MQA, {moe} MoE and 4 dense "
        "sublayers. Only routed experts use packed MXFP4. The full checkpoint includes "
        "vision and the optional three-token MTP drafter. Text estimates omit image "
        "processing and read one input embedding row per token plus the full output head. "
        f"{runtime_note}"
        "FP8 KV and index keys include scales. Page padding is estimated by KV slack. "
        "Three residual streams and replicated projections are modeled. Expert reads "
        "assume independent uniform routing across positions. Side-stream overlap "
        "defaults to zero. Pipeline placement assumes contiguous decoder blocks. "
        "Throughput and token efficiency are uncalibrated. Quality uses the model "
        "card's Artificial Analysis v5.0.2 score at maximum reasoning effort."
    )
    model = Model(
        key=key,
        name=f"Mistral 5 {variant} Preview",
        cat="Mistral",
        color="#C2410C" if variant == "Flash" else "#EA7809",
        total_params=total,
        active_params=active,
        prefill_active_params=prefill_params,
        hybrid_moe=topology,
        active_weight_params=text_params,
        conditional_memory_lookup_bytes_per_token=hidden * 2,
        native_runtime_weight_bytes=resident,
        speculative_profiles=(draft,),
        is_moe=True,
        layers=gdp + sparse + moe + 4,
        hidden_dim=hidden,
        num_heads=heads,
        kv_heads=1,
        head_dim=256,
        is_mla=False,
        attention_layers=sparse,
        kv_layers=sparse,
        sparse_attention_top_k=2048,
        sparse_indexer_layers=sparse,
        sparse_indexer_heads=index_heads,
        sparse_indexer_head_dim=128,
        sparse_indexer_compression_ratio=1,
        sparse_indexer_cache_bytes_per_token=132,
        linear_attention_layers=gdp,
        linear_attention_heads=gdp_heads,
        linear_attention_head_dim=64,
        linear_attention_k_heads=gdp_heads,
        linear_attention_k_head_dim=128,
        linear_attention_conv_kernel=4,
        linear_attention_delta_steps=3,
        moe_latent_dim=latent,
        moe_intermediate_dim=intermediate,
        moe_routed_experts=512,
        moe_active_experts=10,
        moe_shared_experts=1,
        activation_label="Squared ReLU",
        max_context_tokens=1_048_576,
        extra_capabilities=frozenset({"images", "reasoning"}),
        attention_label=f"{gdp} GDP + {sparse} sparse MQA · top 2,048",
        native_precision="mxfp4",
        native_precision_label="Official MXFP4 + BF16",
        native_precision_note=note,
        architecture_note=note,
        quality_confidence=0.65,
    )
    DECEMBER_MODELS[key] = model
    source = ModelArchitectureSource(
        f"https://huggingface.co/{repo}", revision, f"Captured {captured}. {note}", "params.json"
    )
    OPEN_MODEL_ARCHITECTURE_SOURCES[key] = source
    PREVIEW_ASSUMPTIONS[f"model:{key}"] = {
        "captured_at": captured,
        "status": "Open-weight preview",
        "source": f"{source.repository}/tree/{revision}",
        "assumptions": (note,),
    }
    pair, profile = _artifact_profile(
        model_key=key,
        precision_key=model.native_precision,
        label=model.native_precision_label,
        source_repo=repo,
        source_revision=revision,
        total_weight_bytes=size,
        storage_format_counts=counts,
        compute_precision_shares=shares,
        quantized=("Routed experts (MXFP4 with group-32 scales)",),
        retained=("BF16 attention, shared experts, dense layers, embeddings and vision on disk",),
        notes=note,
        quant_algo="MXFP4",
        group_size=32,
        kv_cache_format="FP8",
        captured_at=captured,
        storage_evidence="Pinned consolidated.safetensors.index.json and all shard headers.",
    )
    profile = replace(
        profile,
        active_weight_bytes_per_param_override=active_bytes / text_params,
        active_traffic_evidence=(
            f"Text headers include {text_bf16:,} BF16 values with {text_scales:,} "
            "group-32 scales, FP32 biases and 10 of 512 MXFP4 experts per MoE sublayer. "
            "One BF16 embedding row is charged separately per position."
        ),
        compute_evidence=f"{runtime_note}Operator shares are estimated from active text weights",
        runtime_evidence=(
            f"{runtime_note}Mistral vLLM fork checked 2026-12-18. "
            f"Kernel throughput is uncalibrated. {_MISTRAL5_RUNTIME}"
        ),
    )
    CHECKPOINTS[pair] = profile
    ARTIFACTS[(key, profile.artifact_id)] = profile


_register_mistral5(
    "Flash",
    "mistralai/NemoChonk-Flash-422B-A24B-Preview",
    "418b84aa0a1f4c912fe220f544f515a44b259389",
    total=422.1e9,
    active=24.1e9,
    hidden=5632,
    heads=32,
    sparse=12,
    index_heads=8,
    gdp=40,
    gdp_heads=40,
    moe=36,
    latent=1536,
    intermediate=7168,
    size=258_257_436_246,
    counts={"U8": 221_610_246_144, "BF16": 18_323_557_163, "F32": 18_944},
    text_bf16=14_883_924_523,
    text_scales=0,
    mtp_bf16=266_096_896,
    mtp_scales=0,
    pattern="M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
    draft_shortcut=False,
)
_register_mistral5(
    "Nano",
    "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "734979ee6f2e51b194a223139ce58b00f7a6dde2",
    total=95.2e9,
    active=6.7e9,
    hidden=3072,
    heads=16,
    sparse=8,
    index_heads=4,
    gdp=32,
    gdp_heads=24,
    moe=28,
    latent=768,
    intermediate=4096,
    size=63_283_851_710,
    counts={"U8": 49_627_004_928, "BF16": 6_746_801_375, "F32": 40_811_008},
    text_bf16=4_192_805_087,
    text_scales=38_535_168,
    mtp_bf16=79_074_304,
    mtp_scales=2_260_992,
    pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    draft_shortcut=True,
)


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
        total_params=562_489_982_976 + 1_907_499_120,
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
    active_bytes=LING_TEXT_READ_BYTES,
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
    _limit = 4096 if _late else 32768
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
            "bound before instruction and punctuation masking. Explicit extension allows documents of 8,192 tokens."
        )
    else:
        _note += (
            f" Last-token pooling models the full {_dim}-dimensional output. "
            "The card also reports reduced Matryoshka dimensions."
        )
    if _variant == "small":
        _note += (
            " Ai2 requires eager attention. The card reports 45 GB peak on an A100 at "
            "32,768 tokens. Scratch uses a quadratic score and softmax estimate, "
            "with mixed batches padded to the longest input."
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
                vocab_size={"small": 262_144, "base": 151_936, "large": 151_665, "late": 248_320}[
                    _variant
                ],
                text_params=493_859_776 if _late else 0,
                extended_sequence_length=8192 if _late else 0,
                eager_attention=_variant == "small",
            ),
        ),
        _repo,
        _revision,
        _params * 2,
        {"BF16": _params},
        _note,
        "Pinned BF16 tensor payload, including the separate late-interaction projection.",
    )
