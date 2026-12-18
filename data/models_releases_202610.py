"""Released checkpoints reviewed on 2026-10-27.

Pinned source identities and explicit serving assumptions accompany every entry.
See docs/model-releases-2026-10-27.md. No metadata is fetched at application startup.
"""

from dataclasses import replace

from .model_class import (
    DECISION_PROFILES,
    DecisionProfile,
    EmbeddingProfile,
    Model,
    RealtimeProfile,
    _artifact_profile,
)
from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES, ModelArchitectureSource
from .specs import QuantizationProfile, QuantizationScheme

CHECKPOINTS: dict[tuple[str, str], QuantizationProfile] = {}

RELEASE_CAPTURED_AT = "2026-10-27"
RELEASE_MODELS: dict[str, Model] = {}
RELEASE_EVIDENCE: dict[str, dict] = {}


def _register(
    model: Model,
    repository: str,
    revision: str,
    license_name: str,
    artifact_bytes: int,
    *,
    dtype_counts: dict | None = None,
    storage_evidence: str = "pinned tensor payload bytes",
    compute_shares: dict | None = None,
    active_bpp: float | None = None,
    artifact_exact: bool = True,
    container: str = "safetensors",
    source_note: str = "",
    captured_at: str = RELEASE_CAPTURED_AT,
) -> None:
    note = (
        f"License: {license_name}. Captured {captured_at}. "
        "Closed-form capacity estimate. Throughput is uncalibrated. " + model.architecture_note
    )
    label = model.native_precision_label
    if model.key == "minimax-m3.1-flash":
        label = "Mixed NVFP4 / MXFP8"
    elif model.key == "dory1-4b-2loop":
        label = "MXFP8 W8A16"
    elif model.key.startswith("apertus15"):
        label = "BF16 + FP32 tokenizers"
    model = replace(
        model,
        architecture_note=note,
        quality_confidence=0.0,
        native_precision_label=label,
        native_precision_note=(model.native_precision_note or note)
        + " Cache precision is independent of checkpoint precision; default cache is BF16.",
    )
    RELEASE_MODELS[model.key] = model
    reference = (
        f"https://github.com/{repository}"
        if repository == "facebookresearch/omnilingual-asr"
        else f"https://huggingface.co/{repository}"
    )
    config_path = (
        "src/omnilingual_asr/cards/models/rc_models_v2.yaml"
        if repository == "facebookresearch/omnilingual-asr"
        else "config.json"
    )
    OPEN_MODEL_ARCHITECTURE_SOURCES[model.key] = ModelArchitectureSource(
        reference,
        revision,
        note + " " + source_note,
        config_path,
    )
    RELEASE_EVIDENCE[model.key] = {
        "repository": repository,
        "revision": revision,
        "license": license_name,
        "captured_at": captured_at,
        "checkpoint_bytes": artifact_bytes,
        "storage_evidence": storage_evidence,
        "notes": note + " " + source_note,
    }
    precision = model.native_precision_key
    scheme = None
    if dtype_counts and set(dtype_counts) == {"F32"}:
        scheme = QuantizationScheme("FP32 storage", (), "none")
    elif dtype_counts and "F16" in dtype_counts:
        scheme = QuantizationScheme("FP16 storage + FP32 auxiliary tensors", (), "none")
    if model.key == "granite-speech-5.0-2b":
        dtype_counts = {**(dtype_counts or {}), "I64": 16}
    pair = _artifact_profile(
        model_key=model.key,
        precision_key=precision,
        label=model.native_precision_display,
        source_repo=repository,
        source_revision=revision,
        total_weight_bytes=artifact_bytes,
        storage_format_counts=dtype_counts or {},
        compute_precision_shares=compute_shares or {"bf16": 1.0},
        quantized=() if precision == "bf16" else (model.attention_label,),
        retained=("Full selected serving checkpoint and resident auxiliary components.",),
        notes=note + " " + source_note,
        quant_algo="Unquantized" if precision == "bf16" else model.native_precision_display,
        kv_cache_format="BF16",
        captured_at=captured_at,
        storage_evidence=storage_evidence,
        container=container,
        scheme=scheme,
    )
    CHECKPOINTS[pair[0]] = replace(
        pair[1],
        source_kind="exact" if artifact_exact else "estimate",
        active_weight_bytes_per_param_override=active_bpp,
        source_url=(f"{reference}/tree/{revision}" if container == "pytorch" else ""),
    )


_register(
    replace(
        Model(
            total_params=595776512,
            active_params=595776512,
            is_moe=False,
            layers=28,
            num_heads=16,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=1024,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="qwen3-embedding-0.6b",
            name="Qwen3 Embedding 0.6B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Published embedding serving cap is 32,768 tokens; 4B and 8B configs allow 40,960 architectural positions. Causal decoder attention with last-token pooling; checkpoints contain no generation head despite the ForCausalLM architecture tag.",
            capabilities_override=frozenset(),
            active_weight_params=595776512,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=151_669,
            kind="single",
            output_dim=1024,
            max_sequence_length=32768,
            source="Qwen/Qwen3-Embedding-0.6B",
            pooling="last-token",
            note="Published embedding serving cap is 32,768 tokens; 4B and 8B configs allow 40,960 architectural positions. Causal decoder attention with last-token pooling; checkpoints contain no generation head despite the ForCausalLM architecture tag.",
            label="Qwen3 Embedding 0.6B",
            causal_attention=True,
        ),
    ),
    "Qwen/Qwen3-Embedding-0.6B",
    "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    "apache-2.0",
    1191553024,
    dtype_counts={"BF16": 595776512},
)


_register(
    replace(
        Model(
            total_params=4021774336,
            active_params=4021774336,
            is_moe=False,
            layers=36,
            num_heads=32,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=2560,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="qwen3-embedding-4b",
            name="Qwen3 Embedding 4B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Published embedding serving cap is 32,768 tokens; 4B and 8B configs allow 40,960 architectural positions. Causal decoder attention with last-token pooling; checkpoints contain no generation head despite the ForCausalLM architecture tag.",
            capabilities_override=frozenset(),
            active_weight_params=4021774336,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=151_665,
            kind="single",
            output_dim=2560,
            max_sequence_length=32768,
            source="Qwen/Qwen3-Embedding-4B",
            pooling="last-token",
            note="Published embedding serving cap is 32,768 tokens; 4B and 8B configs allow 40,960 architectural positions. Causal decoder attention with last-token pooling; checkpoints contain no generation head despite the ForCausalLM architecture tag.",
            label="Qwen3 Embedding 4B",
            causal_attention=True,
        ),
    ),
    "Qwen/Qwen3-Embedding-4B",
    "5cf2132abc99cad020ac570b19d031efec650f2b",
    "apache-2.0",
    8043548672,
    dtype_counts={"BF16": 4021774336},
)


_register(
    replace(
        Model(
            total_params=7567295488,
            active_params=7567295488,
            is_moe=False,
            layers=36,
            num_heads=32,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=4096,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="qwen3-embedding-8b",
            name="Qwen3 Embedding 8B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Published embedding serving cap is 32,768 tokens; 4B and 8B configs allow 40,960 architectural positions. Causal decoder attention with last-token pooling; checkpoints contain no generation head despite the ForCausalLM architecture tag.",
            capabilities_override=frozenset(),
            active_weight_params=7567295488,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=151_665,
            kind="single",
            output_dim=4096,
            max_sequence_length=32768,
            source="Qwen/Qwen3-Embedding-8B",
            pooling="last-token",
            note="Published embedding serving cap is 32,768 tokens; 4B and 8B configs allow 40,960 architectural positions. Causal decoder attention with last-token pooling; checkpoints contain no generation head despite the ForCausalLM architecture tag.",
            label="Qwen3 Embedding 8B",
            causal_attention=True,
        ),
    ),
    "Qwen/Qwen3-Embedding-8B",
    "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
    "apache-2.0",
    15134590976,
    dtype_counts={"BF16": 7567295488},
)


_register(
    replace(
        Model(
            total_params=475292928,
            active_params=305423616,
            is_moe=True,
            layers=12,
            num_heads=12,
            kv_heads=12,
            head_dim=64,
            is_mla=False,
            hidden_dim=768,
            max_context_tokens=512,
            quality_confidence=0.0,
            moe_routed_experts=8,
            moe_active_experts=2,
            moe_intermediate_dim=3072,
            native_precision_label="FP32 checkpoint · BF16 compute proxy",
            key="nomic-embed-text-v2-moe",
            name="Nomic Embed Text v2 MoE",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Published FP32 checkpoint residency is 4 bytes per parameter; BF16 compute is an uncalibrated serving proxy. Other weight precision modes require hypothetical conversions. 475,292,928 total parameters; 305,423,616 nominal active parameters derived by subtracting six inactive routed expert shares out of eight, across six MoE layers. The released embedding serving limit is 512 tokens despite a 2,048-position backbone.",
            capabilities_override=frozenset(),
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=250_048,
            kind="single",
            output_dim=768,
            max_sequence_length=512,
            source="nomic-ai/nomic-embed-text-v2-moe",
            pooling="mean",
            note="Published FP32 checkpoint residency is 4 bytes per parameter; BF16 compute is an uncalibrated serving proxy. Other weight precision modes require hypothetical conversions. 475,292,928 total parameters; 305,423,616 nominal active parameters derived by subtracting six inactive routed expert shares out of eight, across six MoE layers. The released embedding serving limit is 512 tokens despite a 2,048-position backbone.",
            label="Nomic Embed Text v2 MoE",
            causal_attention=False,
        ),
    ),
    "nomic-ai/nomic-embed-text-v2-moe",
    "1066b6599d099fbb93dfcb64f9c37a7c9e503e85",
    "apache-2.0",
    1901171712,
    dtype_counts={"F32": 475292928},
    active_bpp=4.0,  # FP32 routed tensors even when using BF16 compute
)


_register(
    replace(
        Model(
            total_params=268098176,
            active_params=268098176,
            is_moe=False,
            layers=18,
            num_heads=4,
            kv_heads=1,
            head_dim=256,
            is_mla=False,
            hidden_dim=640,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="harrier-oss-v1-270m",
            name="Harrier OSS v1 270M",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Causal decoder attention with last-token pooling. Published serving limit is 32,768 tokens. The 270M model uses full attention in all 18 layers; the 27B model uses 52 sliding layers with a 1,024-token window and 10 full layers. The 27B architectural 131,072 positions do not override its embedding serving cap.",
            capabilities_override=frozenset(),
            active_weight_params=268098176,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=262_144,
            kind="single",
            output_dim=640,
            max_sequence_length=32768,
            source="microsoft/harrier-oss-v1-270m",
            pooling="last-token",
            note="Causal decoder attention with last-token pooling. Published serving limit is 32,768 tokens. The 270M model uses full attention in all 18 layers; the 27B model uses 52 sliding layers with a 1,024-token window and 10 full layers. The 27B architectural 131,072 positions do not override its embedding serving cap.",
            label="Harrier OSS v1 270M",
            causal_attention=True,
        ),
    ),
    "microsoft/harrier-oss-v1-270m",
    "31de22b673913c7d658c0f03f792d77c2dcf8ebd",
    "mit",
    536196352,
    dtype_counts={"BF16": 268098176},
)


_register(
    replace(
        Model(
            total_params=596049920,
            active_params=596049920,
            is_moe=False,
            layers=28,
            num_heads=16,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=1024,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="harrier-oss-v1-0.6b",
            name="Harrier OSS v1 0.6B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Causal decoder attention with last-token pooling. Published serving limit is 32,768 tokens. The 270M model uses full attention in all 18 layers; the 27B model uses 52 sliding layers with a 1,024-token window and 10 full layers. The 27B architectural 131,072 positions do not override its embedding serving cap.",
            capabilities_override=frozenset(),
            active_weight_params=596049920,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=151_936,
            kind="single",
            output_dim=1024,
            max_sequence_length=32768,
            source="microsoft/harrier-oss-v1-0.6b",
            pooling="last-token",
            note="Causal decoder attention with last-token pooling. Published serving limit is 32,768 tokens. The 270M model uses full attention in all 18 layers; the 27B model uses 52 sliding layers with a 1,024-token window and 10 full layers. The 27B architectural 131,072 positions do not override its embedding serving cap.",
            label="Harrier OSS v1 0.6B",
            causal_attention=True,
        ),
    ),
    "microsoft/harrier-oss-v1-0.6b",
    "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
    "mit",
    1192099840,
    dtype_counts={"BF16": 596049920},
)


_register(
    replace(
        Model(
            total_params=27009346304,
            active_params=27009346304,
            is_moe=False,
            layers=62,
            num_heads=32,
            kv_heads=16,
            head_dim=128,
            is_mla=False,
            hidden_dim=5376,
            max_context_tokens=32768,
            quality_confidence=0.0,
            local_attention_layers=52,
            local_attention_window=1024,
            key="harrier-oss-v1-27b",
            name="Harrier OSS v1 27B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Causal decoder attention with last-token pooling. Published serving limit is 32,768 tokens. The 270M model uses full attention in all 18 layers; the 27B model uses 52 sliding layers with a 1,024-token window and 10 full layers. The 27B architectural 131,072 positions do not override its embedding serving cap.",
            capabilities_override=frozenset(),
            active_weight_params=27009346304,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=262_208,
            kind="single",
            output_dim=5376,
            max_sequence_length=32768,
            source="microsoft/harrier-oss-v1-27b",
            pooling="last-token",
            note="Causal decoder attention with last-token pooling. Published serving limit is 32,768 tokens. The 270M model uses full attention in all 18 layers; the 27B model uses 52 sliding layers with a 1,024-token window and 10 full layers. The 27B architectural 131,072 positions do not override its embedding serving cap.",
            label="Harrier OSS v1 27B",
            causal_attention=True,
        ),
    ),
    "microsoft/harrier-oss-v1-27b",
    "0c0fc62f6d8af9e8604cb818c412301b103a0093",
    "mit",
    54018692608,
    dtype_counts={"BF16": 27009346304},
)


_register(
    replace(
        Model(
            total_params=494032768,
            active_params=494032768,
            is_moe=False,
            layers=24,
            num_heads=14,
            kv_heads=2,
            head_dim=64,
            is_mla=False,
            hidden_dim=896,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="jina-code-embeddings-0.5b",
            name="Jina Code Embeddings 0.5B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="CC-BY-NC-4.0 open weights for noncommercial use. Causal decoder attention, last-token pooling, and task-specific code retrieval instructions. Published serving cap is 32,768 tokens. The 1.5B config contains apparently copied Matryoshka dimension metadata ending at 896; its pooling configuration and model card establish full 1,536-dimensional output. Use the card for supported truncation dimensions.",
            capabilities_override=frozenset(),
            active_weight_params=494032768,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=151_936,
            kind="single",
            output_dim=896,
            max_sequence_length=32768,
            source="jinaai/jina-code-embeddings-0.5b",
            pooling="last-token",
            note="CC-BY-NC-4.0 open weights for noncommercial use. Causal decoder attention, last-token pooling, and task-specific code retrieval instructions. Published serving cap is 32,768 tokens. The 1.5B config contains apparently copied Matryoshka dimension metadata ending at 896; its pooling configuration and model card establish full 1,536-dimensional output. Use the card for supported truncation dimensions.",
            label="Jina Code Embeddings 0.5B",
            causal_attention=True,
        ),
    ),
    "jinaai/jina-code-embeddings-0.5b",
    "4db235132dafbe56a8b9c5f59b59795ecf58a4a7",
    "cc-by-nc-4.0",
    988065536,
    dtype_counts={"BF16": 494032768},
)


_register(
    replace(
        Model(
            total_params=1543714304,
            active_params=1543714304,
            is_moe=False,
            layers=28,
            num_heads=12,
            kv_heads=2,
            head_dim=128,
            is_mla=False,
            hidden_dim=1536,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="jina-code-embeddings-1.5b",
            name="Jina Code Embeddings 1.5B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="CC-BY-NC-4.0 open weights for noncommercial use. Causal decoder attention, last-token pooling, and task-specific code retrieval instructions. Published serving cap is 32,768 tokens. The 1.5B config contains apparently copied Matryoshka dimension metadata ending at 896; its pooling configuration and model card establish full 1,536-dimensional output. Use the card for supported truncation dimensions.",
            capabilities_override=frozenset(),
            active_weight_params=1543714304,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=151_936,
            kind="single",
            output_dim=1536,
            max_sequence_length=32768,
            source="jinaai/jina-code-embeddings-1.5b",
            pooling="last-token",
            note="CC-BY-NC-4.0 open weights for noncommercial use. Causal decoder attention, last-token pooling, and task-specific code retrieval instructions. Published serving cap is 32,768 tokens. The 1.5B config contains apparently copied Matryoshka dimension metadata ending at 896; its pooling configuration and model card establish full 1,536-dimensional output. Use the card for supported truncation dimensions.",
            label="Jina Code Embeddings 1.5B",
            causal_attention=True,
        ),
    ),
    "jinaai/jina-code-embeddings-1.5b",
    "39aeb4fb9b60f930934c78ae5d749a46287c248a",
    "cc-by-nc-4.0",
    3087428608,
    dtype_counts={"BF16": 1543714304},
)


_register(
    replace(
        Model(
            total_params=2127532032,
            active_params=1720574976,
            is_moe=False,
            layers=28,
            num_heads=16,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=2048,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="qwen3-vl-embedding-2b",
            name="Qwen3 VL Embedding 2B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Published embedding serving limit is 32,768 tokens despite 262,144 architectural positions. Text-input throughput proxy only; the full vision tower remains resident, while image/video encoding, preprocessing and visual token expansion are not simulated. Uses causal decoder attention and last-token pooling; output quantization support is distinct from weight quantization artifacts.",
            capabilities_override=frozenset(),
            active_weight_params=1720574976,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=151_936,
            kind="single",
            output_dim=2048,
            max_sequence_length=32768,
            source="Qwen/Qwen3-VL-Embedding-2B",
            pooling="last-token",
            note="Published embedding serving limit is 32,768 tokens despite 262,144 architectural positions. Text-input throughput proxy only; the full vision tower remains resident, while image/video encoding, preprocessing and visual token expansion are not simulated. Uses causal decoder attention and last-token pooling; output quantization support is distinct from weight quantization artifacts.",
            label="Qwen3 VL Embedding 2B",
            causal_attention=True,
        ),
    ),
    "Qwen/Qwen3-VL-Embedding-2B",
    "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda",
    "apache-2.0",
    4255064064,
    dtype_counts={"BF16": 2127532032},
)


_register(
    replace(
        Model(
            total_params=8144793840,
            active_params=7568405504,
            is_moe=False,
            layers=36,
            num_heads=32,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=4096,
            max_context_tokens=32768,
            quality_confidence=0.0,
            key="qwen3-vl-embedding-8b",
            name="Qwen3 VL Embedding 8B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Published embedding serving limit is 32,768 tokens despite 262,144 architectural positions. Text-input throughput proxy only; the full vision tower remains resident, while image/video encoding, preprocessing and visual token expansion are not simulated. Uses causal decoder attention and last-token pooling; output quantization support is distinct from weight quantization artifacts.",
            capabilities_override=frozenset(),
            active_weight_params=7568405504,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=151_936,
            kind="single",
            output_dim=4096,
            max_sequence_length=32768,
            source="Qwen/Qwen3-VL-Embedding-8B",
            pooling="last-token",
            note="Published embedding serving limit is 32,768 tokens despite 262,144 architectural positions. Text-input throughput proxy only; the full vision tower remains resident, while image/video encoding, preprocessing and visual token expansion are not simulated. Uses causal decoder attention and last-token pooling; output quantization support is distinct from weight quantization artifacts.",
            label="Qwen3 VL Embedding 8B",
            causal_attention=True,
        ),
    ),
    "Qwen/Qwen3-VL-Embedding-8B",
    "2c4565515e0f265c6511776e7193b22c0968ddc7",
    "apache-2.0",
    16289587680,
    dtype_counts={"BF16": 8144793840},
)


_register(
    replace(
        Model(
            total_params=853313920,
            active_params=752721024,
            is_moe=False,
            layers=24,
            num_heads=8,
            kv_heads=2,
            head_dim=256,
            is_mla=False,
            hidden_dim=1024,
            max_context_tokens=4096,
            quality_confidence=0.0,
            attention_layers=6,
            linear_attention_layers=18,
            linear_attention_heads=16,
            linear_attention_head_dim=128,
            linear_attention_k_heads=16,
            linear_attention_k_head_dim=128,
            linear_attention_conv_kernel=4,
            key="vultronretrieverflash-qwen3.5-0.8b",
            name="VultronRetriever Flash 0.8B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Text-input throughput proxy only; full vision tower remains resident. Image encoding, visual token expansion, preprocessing and page throughput are not simulated. The checkpoint explicitly declares causal retrieval attention and native 320-dimensional token vectors for MaxSim. The architecture supports 262,144 positions, but no separate maximum text serving length was found. The suggested 4,096-token planner cap is a conservative proxy, not a vendor limit. Published visual evaluation uses up to 1,792 visual tokens; this overrides saved processor defaults and is not a text sequence limit. The root checkpoint already includes the retrieval projection; exclude its duplicate Sentence Transformers 1_Dense export from resident totals.",
            capabilities_override=frozenset(),
            active_weight_params=752721024,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=248_320,
            kind="late",
            output_dim=320,
            max_sequence_length=4096,
            source="vultr/VultronRetrieverFlash-Qwen3.5-0.8B",
            pooling="token vectors",
            note="Text-input throughput proxy only; full vision tower remains resident. Image encoding, visual token expansion, preprocessing and page throughput are not simulated. The checkpoint explicitly declares causal retrieval attention and native 320-dimensional token vectors for MaxSim. The architecture supports 262,144 positions, but no separate maximum text serving length was found. The suggested 4,096-token planner cap is a conservative proxy, not a vendor limit. Published visual evaluation uses up to 1,792 visual tokens; this overrides saved processor defaults and is not a text sequence limit. The root checkpoint already includes the retrieval projection; exclude its duplicate Sentence Transformers 1_Dense export from resident totals.",
            late_interaction_dim=320,
            label="VultronRetriever Flash 0.8B",
            causal_attention=True,
        ),
    ),
    "vultr/VultronRetrieverFlash-Qwen3.5-0.8B",
    "6f6b6757e9ea3ad93f4f2cbd839bc6f2f0b93739",
    "apache-2.0",
    1706627840,
    dtype_counts={"BF16": 853313920},
)


_register(
    replace(
        Model(
            total_params=4540085056,
            active_params=4206570816,
            is_moe=False,
            layers=32,
            num_heads=16,
            kv_heads=4,
            head_dim=256,
            is_mla=False,
            hidden_dim=2560,
            max_context_tokens=4096,
            quality_confidence=0.0,
            attention_layers=8,
            linear_attention_layers=24,
            linear_attention_heads=32,
            linear_attention_head_dim=128,
            linear_attention_k_heads=16,
            linear_attention_k_head_dim=128,
            linear_attention_conv_kernel=4,
            key="vultronretrievercore-qwen3.5-4.5b",
            name="VultronRetriever Core 4.5B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Text-input throughput proxy only; full vision tower remains resident. Image encoding, visual token expansion, preprocessing and page throughput are not simulated. The checkpoint explicitly declares causal retrieval attention and native 320-dimensional token vectors for MaxSim. The architecture supports 262,144 positions, but no separate maximum text serving length was found. The suggested 4,096-token planner cap is a conservative proxy, not a vendor limit. Published visual evaluation uses up to 1,792 visual tokens; this overrides saved processor defaults and is not a text sequence limit. The root checkpoint already includes the retrieval projection; exclude its duplicate Sentence Transformers 1_Dense export from resident totals.",
            capabilities_override=frozenset(),
            active_weight_params=4206570816,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=248_320,
            kind="late",
            output_dim=320,
            max_sequence_length=4096,
            source="vultr/VultronRetrieverCore-Qwen3.5-4.5B",
            pooling="token vectors",
            note="Text-input throughput proxy only; full vision tower remains resident. Image encoding, visual token expansion, preprocessing and page throughput are not simulated. The checkpoint explicitly declares causal retrieval attention and native 320-dimensional token vectors for MaxSim. The architecture supports 262,144 positions, but no separate maximum text serving length was found. The suggested 4,096-token planner cap is a conservative proxy, not a vendor limit. Published visual evaluation uses up to 1,792 visual tokens; this overrides saved processor defaults and is not a text sequence limit. The root checkpoint already includes the retrieval projection; exclude its duplicate Sentence Transformers 1_Dense export from resident totals.",
            late_interaction_dim=320,
            label="VultronRetriever Core 4.5B",
            causal_attention=True,
        ),
    ),
    "vultr/VultronRetrieverCore-Qwen3.5-4.5B",
    "b0857609ad6db741009a7026e02cf30bd384f54d",
    "apache-2.0",
    9080170112,
    dtype_counts={"BF16": 4540085056},
)


_register(
    replace(
        Model(
            total_params=8394006064,
            active_params=7937995584,
            is_moe=False,
            layers=32,
            num_heads=16,
            kv_heads=4,
            head_dim=256,
            is_mla=False,
            hidden_dim=4096,
            max_context_tokens=4096,
            quality_confidence=0.0,
            attention_layers=8,
            linear_attention_layers=24,
            linear_attention_heads=32,
            linear_attention_head_dim=128,
            linear_attention_k_heads=16,
            linear_attention_k_head_dim=128,
            linear_attention_conv_kernel=4,
            key="vultronretrieverprime-qwen3.5-8b",
            name="VultronRetriever Prime 8B",
            cat="Embeddings",
            color="#3266AD",
            architecture_note="Text-input throughput proxy only; full vision tower remains resident. Image encoding, visual token expansion, preprocessing and page throughput are not simulated. The checkpoint explicitly declares causal retrieval attention and native 320-dimensional token vectors for MaxSim. The architecture supports 262,144 positions, but no separate maximum text serving length was found. The suggested 4,096-token planner cap is a conservative proxy, not a vendor limit. Published visual evaluation uses up to 1,792 visual tokens; this overrides saved processor defaults and is not a text sequence limit. The root checkpoint already includes the retrieval projection; exclude its duplicate Sentence Transformers 1_Dense export from resident totals.",
            capabilities_override=frozenset(),
            active_weight_params=7937995584,
        ),
        embedding_profile=EmbeddingProfile(
            vocab_size=248_320,
            kind="late",
            output_dim=320,
            max_sequence_length=4096,
            source="vultr/VultronRetrieverPrime-Qwen3.5-8B",
            pooling="token vectors",
            note="Text-input throughput proxy only; full vision tower remains resident. Image encoding, visual token expansion, preprocessing and page throughput are not simulated. The checkpoint explicitly declares causal retrieval attention and native 320-dimensional token vectors for MaxSim. The architecture supports 262,144 positions, but no separate maximum text serving length was found. The suggested 4,096-token planner cap is a conservative proxy, not a vendor limit. Published visual evaluation uses up to 1,792 visual tokens; this overrides saved processor defaults and is not a text sequence limit. The root checkpoint already includes the retrieval projection; exclude its duplicate Sentence Transformers 1_Dense export from resident totals.",
            late_interaction_dim=320,
            label="VultronRetriever Prime 8B",
            causal_attention=True,
        ),
    ),
    "vultr/VultronRetrieverPrime-Qwen3.5-8B",
    "ca8bc3c904d845761a942965e4c27734a3e45ac1",
    "apache-2.0",
    16788012128,
    dtype_counts={"BF16": 8394006064},
)


DECISION_PROFILES["d3"] = DecisionProfile(
    max_sequence_length=262144,
    source="https://huggingface.co/vllm-sr/d3/blob/20f37b9a892acc13d4b07a4f3c4f11b2518c615c/README.md",
    note="Noncausal full attention and causal Gated DeltaNet layers. Each question re-encodes the state in its own row; no cross-question prefix reuse. Vision weights resident; image/video encoder time is unmodeled. Config position ceiling262144; released runtime max_length null, long-context accuracy uncalibrated. Text-only closed-form throughput proxy.",
    causal_attention=False,
    forward_per_question=True,
    max_options=255,
    vocab_size=248_320,
)


_register(
    Model(
        key="d3",
        name="vLLM d3 27B",
        cat="vLLM Semantic Router",
        color="#0F766E",
        total_params=26086635760,
        active_params=25625905664,
        is_moe=False,
        layers=64,
        num_heads=24,
        kv_heads=4,
        head_dim=256,
        is_mla=False,
        hidden_dim=5120,
        attention_layers=16,
        kv_layers=16,
        max_context_tokens=262144,
        quality_confidence=0.0,
        linear_attention_layers=48,
        linear_attention_heads=48,
        linear_attention_head_dim=128,
        linear_attention_k_heads=16,
        linear_attention_k_head_dim=128,
        linear_attention_conv_kernel=4,
        native_precision_label="BF16 backbone + FP32 decision readout",
        architecture_note="Noncausal full attention and causal Gated DeltaNet layers. Each question re-encodes the state in its own row; no cross-question prefix reuse. Vision weights resident; image/video encoder time is unmodeled. Config position ceiling262144; released runtime max_length null, long-context accuracy uncalibrated. Text-only closed-form throughput proxy.",
        capabilities_override=frozenset(),
        active_weight_params=25625905664,
    ),
    "vllm-sr/d3",
    "20f37b9a892acc13d4b07a4f3c4f11b2518c615c",
    "apache-2.0",
    52175882720,
    dtype_counts={"BF16": 26085330160, "F32": 1305600},
    active_bpp=None,
    artifact_exact=True,
    storage_evidence="pinned component tensor bytes",
    source_note=(
        'Pinned base/component dependency: {"download_required": false, "note": "complete fine-tuned '
        'checkpoint; source base must not be counted again", "repo": "Qwen/Qwen3.8-27B", "revision": '
        '"1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"}'
    ),
)


DECISION_PROFILES["d3-flash"] = DecisionProfile(
    max_sequence_length=262144,
    source="https://huggingface.co/vllm-sr/d3-flash/blob/13dc1cc8ef23caefa765907e1d764751e5629f7d/README.md",
    note="Noncausal full attention and causal Gated DeltaNet layers. Each question re-encodes the state in its own row; no cross-question prefix reuse. Vision weights resident; image/video encoder time is unmodeled. Config position ceiling262144; released runtime max_length null, long-context accuracy uncalibrated. Text-only closed-form throughput proxy.",
    causal_attention=False,
    forward_per_question=True,
    max_options=255,
    vocab_size=248_320,
)


_register(
    Model(
        key="d3-flash",
        name="vLLM d3 Flash 9B",
        cat="vLLM Semantic Router",
        color="#0F766E",
        total_params=8393739504,
        active_params=7937729024,
        is_moe=False,
        layers=32,
        num_heads=16,
        kv_heads=4,
        head_dim=256,
        is_mla=False,
        hidden_dim=4096,
        attention_layers=8,
        kv_layers=8,
        max_context_tokens=262144,
        quality_confidence=0.0,
        linear_attention_layers=24,
        linear_attention_heads=32,
        linear_attention_head_dim=128,
        linear_attention_k_heads=16,
        linear_attention_k_head_dim=128,
        linear_attention_conv_kernel=4,
        native_precision_label="BF16 backbone + FP32 decision readout",
        architecture_note="Noncausal full attention and causal Gated DeltaNet layers. Each question re-encodes the state in its own row; no cross-question prefix reuse. Vision weights resident; image/video encoder time is unmodeled. Config position ceiling262144; released runtime max_length null, long-context accuracy uncalibrated. Text-only closed-form throughput proxy.",
        capabilities_override=frozenset(),
        active_weight_params=7937729024,
    ),
    "vllm-sr/d3-flash",
    "13dc1cc8ef23caefa765907e1d764751e5629f7d",
    "apache-2.0",
    16789567968,
    dtype_counts={"BF16": 8392695024, "F32": 1044480},
    active_bpp=None,
    artifact_exact=True,
    storage_evidence="pinned component tensor bytes",
    source_note=(
        'Pinned base/component dependency: {"download_required": false, "note": "complete fine-tuned '
        'checkpoint; source base must not be counted again", "repo": "Qwen/Qwen3.5-9B", "revision": '
        '"c202236235762e1c871ad0ccb60c8ee5ba337b9a"}'
    ),
)


DECISION_PROFILES["julia-1"] = DecisionProfile(
    max_sequence_length=8192,
    source="https://huggingface.co/SupersonicLabs/Julia-1/blob/a85b127321d580d65176c89ced8273f305745d85/README.md",
    note="22-layer bidirectional mmBERT encoder (8 global,14 sliding128) plus2 full attention decision layers. Separate state+question row per question; batching does not share state encoding. Local128 is total bidirectional local window. Extra head/MLP geometry differs from backbone; transformer FLOPs are conservative approximation. No persistent autoregressive KV cache.",
    causal_attention=False,
    forward_per_question=True,
    max_options=20,
    vocab_size=256_000,
)


_register(
    Model(
        key="julia-1",
        name="Julia 1",
        cat="Supersonic Labs",
        color="#0F766E",
        total_params=144292870,
        active_params=144292870,
        is_moe=False,
        layers=24,
        num_heads=6,
        kv_heads=6,
        head_dim=64,
        is_mla=False,
        hidden_dim=384,
        attention_layers=24,
        kv_layers=0,
        max_context_tokens=8192,
        quality_confidence=0.0,
        local_attention_layers=14,
        local_attention_window=128,
        local_attention_heads=6,
        local_attention_head_dim=64,
        local_kv_heads=6,
        local_kv_head_dim=64,
        native_precision_label="Native FP32 storage; BF16 autocast compute",
        architecture_note="22-layer bidirectional mmBERT encoder (8 global,14 sliding128) plus2 full attention decision layers. Separate state+question row per question; batching does not share state encoding. Local128 is total bidirectional local window. Extra head/MLP geometry differs from backbone; transformer FLOPs are conservative approximation. No persistent autoregressive KV cache.",
        capabilities_override=frozenset(),
        active_weight_params=144292870,
    ),
    "SupersonicLabs/Julia-1",
    "a85b127321d580d65176c89ced8273f305745d85",
    "apache-2.0",
    577171480,
    dtype_counts={"F32": 144292870},
    active_bpp=4.0,
    artifact_exact=True,
    storage_evidence="pinned component tensor bytes",
    source_note="",
)


DECISION_PROFILES["laya-multilingual"] = DecisionProfile(
    max_sequence_length=8192,
    source="https://huggingface.co/convaiinnovations/laya-multilingual/blob/1720e3e3357cfe1e281542e223f8273b0890ca34/README.md",
    note="22-layer bidirectional mmBERT encoder (8 global,14 sliding128) plus2 full attention decision layers. Separate state+question row per question; batching does not share state encoding. Local128 is total bidirectional local window. Extra head/MLP geometry differs from backbone; transformer FLOPs are conservative approximation. No persistent autoregressive KV cache.",
    causal_attention=False,
    forward_per_question=True,
    max_options=0,
    vocab_size=256_000,
)


_register(
    Model(
        key="laya-multilingual",
        name="Laya Multilingual",
        cat="Convai Innovations",
        color="#0F766E",
        total_params=321908998,
        active_params=321908998,
        is_moe=False,
        layers=24,
        num_heads=12,
        kv_heads=12,
        head_dim=64,
        is_mla=False,
        hidden_dim=768,
        attention_layers=24,
        kv_layers=0,
        max_context_tokens=8192,
        quality_confidence=0.0,
        local_attention_layers=14,
        local_attention_window=128,
        local_attention_heads=12,
        local_attention_head_dim=64,
        local_kv_heads=12,
        local_kv_head_dim=64,
        native_precision_label="FP16 checkpoint; FP32 runtime storage; BF16 autocast compute",
        architecture_note="22-layer bidirectional mmBERT encoder (8 global,14 sliding128) plus2 full attention decision layers. Separate state+question row per question; batching does not share state encoding. Local128 is total bidirectional local window. Extra head/MLP geometry differs from backbone; transformer FLOPs are conservative approximation. No persistent autoregressive KV cache.",
        native_runtime_weight_bytes=1287635992,
        capabilities_override=frozenset(),
        active_weight_params=321908998,
    ),
    "convaiinnovations/laya-multilingual",
    "1720e3e3357cfe1e281542e223f8273b0890ca34",
    "apache-2.0",
    643818002,
    dtype_counts={"F32": 3, "F16": 321908995},
    active_bpp=4.0,
    artifact_exact=True,
    storage_evidence="pinned component tensor bytes",
    source_note="",
)


# Adapter-only releases use the 248,320-row vocabulary of the pinned Qwen3.5 bases.
DECISION_PROFILES["strands-decider-2b-qwen35-v1"] = DecisionProfile(
    max_sequence_length=4096,
    source="https://huggingface.co/StrandsAgents/strands-decider-2B-qwen3.5-v1-2610/blob/216d1ccb46a9e9b036eb9187b248db98480f77d4/README.md",
    note="Text-only serving torso excludes vision and MTP. Rank48 soup adapter remains resident in FP32 plus3,151,360-parameter FP32 stacked pointer head. Default runtime reuses state KV/recurrent prefix across questions; conservative per-question fallback estimate does not credit this optimization. 4096 combined-token evaluation/runtime window; base positional ceiling262144 is not serving cap.",
    causal_attention=True,
    forward_per_question=True,
    max_options=0,
    vocab_size=248_320,
)


_register(
    Model(
        key="strands-decider-2b-qwen35-v1",
        name="Strands Decider 2B Qwen3.5 v1",
        cat="Strands Agents",
        color="#0F766E",
        total_params=1935434048,
        active_params=1935434048,
        is_moe=False,
        layers=24,
        num_heads=8,
        kv_heads=2,
        head_dim=256,
        is_mla=False,
        hidden_dim=2048,
        attention_layers=6,
        kv_layers=6,
        max_context_tokens=4096,
        quality_confidence=0.0,
        linear_attention_layers=18,
        linear_attention_heads=16,
        linear_attention_head_dim=128,
        linear_attention_k_heads=16,
        linear_attention_k_head_dim=128,
        linear_attention_conv_kernel=4,
        native_precision_label="BF16 text torso + FP32 rank48 adapter/head",
        architecture_note="Text-only serving torso excludes vision and MTP. Rank48 soup adapter remains resident in FP32 plus3,151,360-parameter FP32 stacked pointer head. Default runtime reuses state KV/recurrent prefix across questions; conservative per-question fallback estimate does not credit this optimization. 4096 combined-token evaluation/runtime window; base positional ceiling262144 is not serving cap.",
        capabilities_override=frozenset(),
        active_weight_params=1935434048,
    ),
    "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610",
    "216d1ccb46a9e9b036eb9187b248db98480f77d4",
    "apache-2.0",
    3978091200,
    dtype_counts={},
    active_bpp=None,
    artifact_exact=True,
    storage_evidence="pinned component tensor bytes",
    source_note=(
        'Pinned base/component dependency: {"config": '
        '"https://huggingface.co/Qwen/Qwen3.5-2B-Base/resolve/b1485b2fa6dfa1287294f269f5fb618e03d52d7c/config.json", '
        '"created_at": "2026-02-28T23:57:23.000Z", "download_required": true, "gated": false, "license": '
        '"apache-2.0", "repo": "Qwen/Qwen3.5-2B-Base", "resident_selection": "model.language_model.* '
        'only; tied embedding retained once; visual and mtp tensors excluded", "revision": '
        '"b1485b2fa6dfa1287294f269f5fb618e03d52d7c", "source": '
        '"https://huggingface.co/Qwen/Qwen3.5-2B-Base/blob/b1485b2fa6dfa1287294f269f5fb618e03d52d7c/README.md", '
        '"training_revision_note": "inferred: Hub main at training time; hosts did not pin it"}'
    ),
)


DECISION_PROFILES["kev-4b"] = DecisionProfile(
    max_sequence_length=8192,
    source="https://huggingface.co/jaredpalmer/kev-4b/blob/6cfce5c2fa4b4bd64026336ab649c5ca78857d52/README.md",
    note="Serving conversion: rank16 LoRA merged into BF16 text torso; FP32 two-projection pointer head retained. Vision and MTP tensors excluded. 8192 validated context; state served up to65536 plus8192 per question is not equally validated. Default hybrid runtime shares state prefix; conservative independent-question estimate does not credit reuse. BF16 serving differs from exact FP32 evaluation.",
    causal_attention=True,
    forward_per_question=True,
    max_options=0,
    vocab_size=248_320,
)


_register(
    Model(
        key="kev-4b",
        name="Kev 4B",
        cat="Jared Palmer",
        color="#0F766E",
        total_params=4207062528,
        active_params=4207062528,
        is_moe=False,
        layers=32,
        num_heads=16,
        kv_heads=4,
        head_dim=256,
        is_mla=False,
        hidden_dim=2560,
        attention_layers=8,
        kv_layers=8,
        max_context_tokens=8192,
        quality_confidence=0.0,
        linear_attention_layers=24,
        linear_attention_heads=32,
        linear_attention_head_dim=128,
        linear_attention_k_heads=16,
        linear_attention_k_head_dim=128,
        linear_attention_conv_kernel=4,
        native_precision_label="Derived BF16 merged serving conversion",
        architecture_note="Serving conversion: rank16 LoRA merged into BF16 text torso; FP32 two-projection pointer head retained. Vision and MTP tensors excluded. 8192 validated context; state served up to65536 plus8192 per question is not equally validated. Default hybrid runtime shares state prefix; conservative independent-question estimate does not credit reuse. BF16 serving differs from exact FP32 evaluation.",
        capabilities_override=frozenset(),
        active_weight_params=4207062528,
    ),
    "jaredpalmer/kev-4b",
    "6cfce5c2fa4b4bd64026336ab649c5ca78857d52",
    "apache-2.0",
    8416747520,
    dtype_counts={},
    active_bpp=None,
    artifact_exact=False,
    storage_evidence="derived merged serving conversion; not a released checkpoint artifact",
    source_note=(
        'Pinned base/component dependency: {"config": '
        '"https://huggingface.co/Qwen/Qwen3.5-4B-Base/resolve/1001bb4d826a52d1f399e183466143f4da7b741b/config.json", '
        '"created_at": "2026-02-27T13:20:09.000Z", "download_required": true, "gated": false, "license": '
        '"apache-2.0", "repo": "Qwen/Qwen3.5-4B-Base", "resident_selection": "model.language_model.* '
        "only; merge adapter once and release adapter tensors; tied embedding retained once; visual and "
        'mtp excluded", "revision": "1001bb4d826a52d1f399e183466143f4da7b741b", "source": '
        '"https://huggingface.co/Qwen/Qwen3.5-4B-Base/blob/1001bb4d826a52d1f399e183466143f4da7b741b/README.md"}'
    ),
)


DECISION_PROFILES["granite-switch-4.1-8b-decision"] = DecisionProfile(
    max_sequence_length=131072,
    source="https://huggingface.co/ibm-granite/granite-switch-4.1-8b/blob/83a46a256ecda57e9e89e0f688b7c4ed20f35713/README.md",
    note="Full composed text checkpoint resident including both adapter banks; only decision adapter active. Config num_hidden_layers includes2 analytic switch cache slots: actual learned decoder layers are40/64. Decision softmax reads first-position option-label logits, one request/question forward; no decode loop. Extra ASR is lazy external dependency, excluded from text-only decision residency. Shared chat/decision aliases do not imply independent model pools.",
    causal_attention=True,
    forward_per_question=True,
    max_options=0,
    vocab_size=100_355,
)


_register(
    Model(
        key="granite-switch-4.1-8b-decision",
        name="Granite Switch4.1 8B Decisions",
        cat="IBM Granite",
        color="#0F766E",
        total_params=8776400896,
        active_params=8578482176,
        is_moe=False,
        layers=40,
        num_heads=32,
        kv_heads=8,
        head_dim=128,
        is_mla=False,
        hidden_dim=4096,
        attention_layers=40,
        kv_layers=40,
        max_context_tokens=131072,
        quality_confidence=0.0,
        native_precision_label="BF16 base+both padded adapters; FP32/I64 switch buffers",
        architecture_note="Full composed text checkpoint resident including both adapter banks; only decision adapter active. Config num_hidden_layers includes2 analytic switch cache slots: actual learned decoder layers are40/64. Decision softmax reads first-position option-label logits, one request/question forward; no decode loop. Extra ASR is lazy external dependency, excluded from text-only decision residency. Shared chat/decision aliases do not imply independent model pools.",
        capabilities_override=frozenset(),
        active_weight_params=8578482176,
    ),
    "ibm-granite/granite-switch-4.1-8b",
    "83a46a256ecda57e9e89e0f688b7c4ed20f35713",
    "apache-2.0",
    17554128920,
    dtype_counts={"BF16": 8776400896, "I64": 100355, "F32": 131072},
    active_bpp=None,
    artifact_exact=True,
    storage_evidence="pinned component tensor bytes",
    source_note="",
)


_register(
    Model(
        key="granite-switch-4.1-8b",
        name="Granite Switch4.1 8B Chat",
        cat="IBM Granite",
        color="#0F766E",
        total_params=8776400896,
        active_params=8_380_551_168 + 3 * 4096,
        is_moe=False,
        layers=40,
        num_heads=32,
        kv_heads=8,
        head_dim=128,
        is_mla=False,
        hidden_dim=4096,
        attention_layers=40,
        kv_layers=40,
        max_context_tokens=131072,
        quality_confidence=0.0,
        native_precision_label="BF16 base+both padded adapters; FP32/I64 switch buffers",
        architecture_note=(
            "The pinned BUILD.md lists 8,380,551,168 base parameters. The composed model adds "
            "three tied vocabulary rows. Both adapter banks remain resident. Ordinary chat "
            "assumes no adapter control token and skips adapter work. Kernel overhead is "
            "uncalibrated. The model has 40 learned layers and two extra switch cache slots. "
            "Separate assignments reserve independent copies. External ASR is excluded."
        ),
        capabilities_override=frozenset({"tools"}),
        active_weight_params=8_380_551_168 + 3 * 4096,
    ),
    "ibm-granite/granite-switch-4.1-8b",
    "83a46a256ecda57e9e89e0f688b7c4ed20f35713",
    "apache-2.0",
    17554128920,
    dtype_counts={"BF16": 8776400896, "I64": 100355, "F32": 131072},
    active_bpp=2.0,  # Active chat matrices are BF16. Switch lookup buffers stay resident.
)


DECISION_PROFILES["granite-switch-4.1-30b-decision"] = DecisionProfile(
    max_sequence_length=131072,
    source="https://huggingface.co/ibm-granite/granite-switch-4.1-30b/blob/d0a8805f1c0348f17c0ccb8f7352f149b80103b4/README.md",
    note="Full composed text checkpoint resident including both adapter banks; only decision adapter active. Config num_hidden_layers includes2 analytic switch cache slots: actual learned decoder layers are40/64. Decision softmax reads first-position option-label logits, one request/question forward; no decode loop. Extra ASR is lazy external dependency, excluded from text-only decision residency. Shared chat/decision aliases do not imply independent model pools.",
    causal_attention=True,
    forward_per_question=True,
    max_options=0,
    vocab_size=100_355,
)


_register(
    Model(
        key="granite-switch-4.1-30b-decision",
        name="Granite Switch4.1 30B Decisions",
        cat="IBM Granite",
        color="#0F766E",
        total_params=29989814272,
        active_params=29427777536,
        is_moe=False,
        layers=64,
        num_heads=32,
        kv_heads=8,
        head_dim=128,
        is_mla=False,
        hidden_dim=4096,
        attention_layers=64,
        kv_layers=64,
        max_context_tokens=131072,
        quality_confidence=0.0,
        native_precision_label="BF16 base+both padded adapters; FP32/I64 switch buffers",
        architecture_note="Full composed text checkpoint resident including both adapter banks; only decision adapter active. Config num_hidden_layers includes2 analytic switch cache slots: actual learned decoder layers are40/64. Decision softmax reads first-position option-label logits, one request/question forward; no decode loop. Extra ASR is lazy external dependency, excluded from text-only decision residency. Shared chat/decision aliases do not imply independent model pools.",
        capabilities_override=frozenset(),
        active_weight_params=29427777536,
    ),
    "ibm-granite/granite-switch-4.1-30b",
    "d0a8805f1c0348f17c0ccb8f7352f149b80103b4",
    "apache-2.0",
    59980955672,
    dtype_counts={"BF16": 29989814272, "I64": 100355, "F32": 131072},
    active_bpp=None,
    artifact_exact=True,
    storage_evidence="pinned component tensor bytes",
    source_note="",
)


_register(
    Model(
        key="granite-switch-4.1-30b",
        name="Granite Switch4.1 30B Chat",
        cat="IBM Granite",
        color="#0F766E",
        total_params=29989814272,
        active_params=28_865_728_512 + 3 * 4096,
        is_moe=False,
        layers=64,
        num_heads=32,
        kv_heads=8,
        head_dim=128,
        is_mla=False,
        hidden_dim=4096,
        attention_layers=64,
        kv_layers=64,
        max_context_tokens=131072,
        quality_confidence=0.0,
        native_precision_label="BF16 base+both padded adapters; FP32/I64 switch buffers",
        architecture_note=(
            "The pinned BUILD.md lists 28,865,728,512 base parameters. The composed model adds "
            "three tied vocabulary rows. Both adapter banks remain resident. Ordinary chat "
            "assumes no adapter control token and skips adapter work. Kernel overhead is "
            "uncalibrated. The model has 64 learned layers and two extra switch cache slots. "
            "Separate assignments reserve independent copies. External ASR is excluded."
        ),
        capabilities_override=frozenset({"tools"}),
        active_weight_params=28_865_728_512 + 3 * 4096,
    ),
    "ibm-granite/granite-switch-4.1-30b",
    "d0a8805f1c0348f17c0ccb8f7352f149b80103b4",
    "apache-2.0",
    59980955672,
    dtype_counts={"BF16": 29989814272, "I64": 100355, "F32": 131072},
    active_bpp=2.0,  # Active chat matrices are BF16. Switch lookup buffers stay resident.
)


_register(
    replace(
        Model(
            key="qwen3-asr-0.6b",
            name="Qwen3 ASR 0.6B",
            cat="Audio",
            color="#2563EB",
            total_params=938008576,
            active_params=938008576,
            is_moe=False,
            layers=28,
            num_heads=16,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=1024,
            attention_query_heads=16,
            max_context_tokens=65536,
            native_precision="bf16",
            native_precision_label="Official BF16 checkpoint; 1.876 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Encoder count includes its output projector; charge at 13Hz as one conservative component. n_window=50 causes 100 mel-frame convolution chunks, each outputting13 vectors; n_window_infer=800 permits attention over8 seconds=104 vectors. No exact per-stage conv FLOP decomposition. Top-level checkpoint contains separately serialized language input embeddings and lm_head. Counts retain both physical tensors; nested text config tie_word_embeddings alone must not be used to subtract bytes. Forced aligner is optional, separate checkpoint and not included in resident totals.",
            capabilities_override=frozenset(),
            active_weight_params=938008576,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline ASR",
            tokens_per_second=6.0,
            audio_ms_per_token=166.66666666666666,
            target_delay_ms=30000,
            state_tokens=634,
            source="https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 6.0tokens/s is a workload assumption.",
            audio_encoder_params=186376192,
            audio_tokens_per_step=1,
            audio_attention_layers=18,
            audio_attention_heads=14,
            audio_attention_head_dim=64,
            audio_attention_window=104,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=13.0,
            audio_embedding_rate=13.0,
            decoder_params=751632384,
            cross_attention=False,
        ),
    ),
    "Qwen/Qwen3-ASR-0.6B",
    "5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
    "apache-2.0",
    1876017152,
    dtype_counts={"BF16": 938008576},
    source_note=(
        "Sources: "
        '["https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/README.md", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/config.json", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/model.safetensors"]'
    ),
)


_register(
    replace(
        Model(
            key="qwen3-asr-0.6b-streaming",
            name="Qwen3 ASR 0.6B Streaming",
            cat="Audio",
            color="#2563EB",
            total_params=938008576,
            active_params=938008576,
            is_moe=False,
            layers=28,
            num_heads=16,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=1024,
            attention_query_heads=16,
            max_context_tokens=65536,
            native_precision="bf16",
            native_precision_label="Official BF16 checkpoint; 1.876 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Encoder count includes its output projector; charge at 13Hz as one conservative component. n_window=50 causes 100 mel-frame convolution chunks, each outputting13 vectors; n_window_infer=800 permits attention over8 seconds=104 vectors. No exact per-stage conv FLOP decomposition. Top-level checkpoint contains separately serialized language input embeddings and lm_head. Counts retain both physical tensors; nested text config tie_word_embeddings alone must not be used to subtract bytes. Forced aligner is optional, separate checkpoint and not included in resident totals.",
            capabilities_override=frozenset(),
            active_weight_params=938008576,
        ),
        realtime_profile=RealtimeProfile(
            label="Streaming ASR",
            tokens_per_second=6,
            audio_ms_per_token=1000 / 6,
            target_delay_ms=2000,
            state_tokens=634,
            source="https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. The single-stream vLLM wrapper resends accumulated audio every 2 s. Model a 30 s session with six new transcript tokens/s and five regenerated tokens per update. Size for the last update, including prior text, without batch weight reuse or prefix caching.",
            audio_encoder_params=186376192,
            audio_tokens_per_step=1,
            audio_attention_layers=18,
            audio_attention_heads=14,
            audio_attention_head_dim=64,
            audio_attention_window=104,
            streaming=True,
            audio_chunk_seconds=30.0,
            audio_frame_rate=13.0,
            audio_embedding_rate=13.0,
            decoder_params=751632384,
            cross_attention=False,
            update_seconds=2,
            rollback_tokens=5,
        ),
    ),
    "Qwen/Qwen3-ASR-0.6B",
    "5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
    "apache-2.0",
    1876017152,
    dtype_counts={"BF16": 938008576},
    source_note=(
        "Sources: "
        '["https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/README.md", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/config.json", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-0.6B/blob/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/model.safetensors", '
        '"https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/qwen_asr/inference/qwen3_asr.py"]'
    ),
)


_register(
    replace(
        Model(
            key="qwen3-asr-1.7b",
            name="Qwen3 ASR 1.7B",
            cat="Audio",
            color="#2563EB",
            total_params=2349217408,
            active_params=2349217408,
            is_moe=False,
            layers=28,
            num_heads=16,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=2048,
            attention_query_heads=16,
            max_context_tokens=65536,
            native_precision="bf16",
            native_precision_label="Official BF16 checkpoint; 4.698 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Encoder count includes its output projector; charge at 13Hz as one conservative component. n_window=50 causes 100 mel-frame convolution chunks, each outputting13 vectors; n_window_infer=800 permits attention over8 seconds=104 vectors. No exact per-stage conv FLOP decomposition. Top-level checkpoint contains separately serialized language input embeddings and lm_head. Counts retain both physical tensors; nested text config tie_word_embeddings alone must not be used to subtract bytes. Forced aligner is optional, separate checkpoint and not included in resident totals.",
            capabilities_override=frozenset(),
            active_weight_params=2349217408,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline ASR",
            tokens_per_second=6.0,
            audio_ms_per_token=166.66666666666666,
            target_delay_ms=30000,
            state_tokens=634,
            source="https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 6.0tokens/s is a workload assumption.",
            audio_encoder_params=317477504,
            audio_tokens_per_step=1,
            audio_attention_layers=24,
            audio_attention_heads=16,
            audio_attention_head_dim=64,
            audio_attention_window=104,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=13.0,
            audio_embedding_rate=13.0,
            decoder_params=2031739904,
            cross_attention=False,
        ),
    ),
    "Qwen/Qwen3-ASR-1.7B",
    "7278e1e70fe206f11671096ffdd38061171dd6e5",
    "apache-2.0",
    4698434816,
    dtype_counts={"BF16": 2349217408},
    source_note=(
        "Sources: "
        '["https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/README.md", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/config.json", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/model-00001-of-00002.safetensors", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/model-00002-of-00002.safetensors", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/model.safetensors.index.json"]'
    ),
)


_register(
    replace(
        Model(
            key="qwen3-asr-1.7b-streaming",
            name="Qwen3 ASR 1.7B Streaming",
            cat="Audio",
            color="#2563EB",
            total_params=2349217408,
            active_params=2349217408,
            is_moe=False,
            layers=28,
            num_heads=16,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=2048,
            attention_query_heads=16,
            max_context_tokens=65536,
            native_precision="bf16",
            native_precision_label="Official BF16 checkpoint; 4.698 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Encoder count includes its output projector; charge at 13Hz as one conservative component. n_window=50 causes 100 mel-frame convolution chunks, each outputting13 vectors; n_window_infer=800 permits attention over8 seconds=104 vectors. No exact per-stage conv FLOP decomposition. Top-level checkpoint contains separately serialized language input embeddings and lm_head. Counts retain both physical tensors; nested text config tie_word_embeddings alone must not be used to subtract bytes. Forced aligner is optional, separate checkpoint and not included in resident totals.",
            capabilities_override=frozenset(),
            active_weight_params=2349217408,
        ),
        realtime_profile=RealtimeProfile(
            label="Streaming ASR",
            tokens_per_second=6,
            audio_ms_per_token=1000 / 6,
            target_delay_ms=2000,
            state_tokens=634,
            source="https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. The single-stream vLLM wrapper resends accumulated audio every 2 s. Model a 30 s session with six new transcript tokens/s and five regenerated tokens per update. Size for the last update, including prior text, without batch weight reuse or prefix caching.",
            audio_encoder_params=317477504,
            audio_tokens_per_step=1,
            audio_attention_layers=24,
            audio_attention_heads=16,
            audio_attention_head_dim=64,
            audio_attention_window=104,
            streaming=True,
            audio_chunk_seconds=30.0,
            audio_frame_rate=13.0,
            audio_embedding_rate=13.0,
            decoder_params=2031739904,
            cross_attention=False,
            update_seconds=2,
            rollback_tokens=5,
        ),
    ),
    "Qwen/Qwen3-ASR-1.7B",
    "7278e1e70fe206f11671096ffdd38061171dd6e5",
    "apache-2.0",
    4698434816,
    dtype_counts={"BF16": 2349217408},
    source_note=(
        "Sources: "
        '["https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/README.md", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/config.json", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/model-00001-of-00002.safetensors", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/model-00002-of-00002.safetensors", '
        '"https://huggingface.co/Qwen/Qwen3-ASR-1.7B/blob/7278e1e70fe206f11671096ffdd38061171dd6e5/model.safetensors.index.json", '
        '"https://github.com/QwenLM/Qwen3-ASR/blob/7c6daf77a2421100f5fb066495372c00129d39ff/qwen_asr/inference/qwen3_asr.py"]'
    ),
)


_register(
    replace(
        Model(
            key="granite-speech-5.0-2b",
            name="IBM Granite Speech 5.0 2B",
            cat="Audio",
            color="#2563EB",
            total_params=2313207132,
            active_params=2313207132,
            is_moe=False,
            layers=40,
            num_heads=16,
            kv_heads=4,
            head_dim=128,
            is_mla=False,
            hidden_dim=2048,
            attention_query_heads=16,
            max_context_tokens=16384,
            native_precision="bf16",
            native_precision_label="Official BF16 checkpoint; 4.626 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Checkpoint has16 int64 buffers (128 bytes) beyond floating parameter count; exact stored tensor bytes include them. out_llm.safetensors is an auxiliary duplicate/export file and is NOT loaded in addition to model.safetensors. Encoder 50Hz at 4s block attention; q-former downsample5 to10 acoustic embeddings/s into decoder. Projector work at10Hz is a proxy (two q-former layers perform cross-attention to15-frame blocks).",
            capabilities_override=frozenset(),
            active_weight_params=2313207132,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline ASR",
            tokens_per_second=6.0,
            audio_ms_per_token=166.66666666666666,
            target_delay_ms=30000,
            state_tokens=544,
            source="https://huggingface.co/ibm-granite/granite-speech-5.0-2b/blob/c684620bb54fc89d14ba27256b23bbc9e09ba764/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 6.0tokens/s is a workload assumption. Projector parameters are included in encoder component and charged at encoder frame rate, conservatively overestimating work after frame merging.",
            audio_encoder_params=475931996,
            audio_tokens_per_step=1,
            audio_attention_layers=16,
            audio_attention_heads=8,
            audio_attention_head_dim=128,
            audio_attention_window=200,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=50,
            audio_embedding_rate=10,
            decoder_params=1837275136,
            cross_attention=False,
        ),
    ),
    "ibm-granite/granite-speech-5.0-2b",
    "c684620bb54fc89d14ba27256b23bbc9e09ba764",
    "apache-2.0",
    4626414392,
    dtype_counts={"I64": 16, "BF16": 2313207132},
    source_note=(
        "Sources: "
        '["https://huggingface.co/ibm-granite/granite-speech-5.0-2b/blob/c684620bb54fc89d14ba27256b23bbc9e09ba764/README.md", '
        '"https://huggingface.co/ibm-granite/granite-speech-5.0-2b/blob/c684620bb54fc89d14ba27256b23bbc9e09ba764/config.json", '
        '"https://huggingface.co/ibm-granite/granite-speech-5.0-2b/blob/c684620bb54fc89d14ba27256b23bbc9e09ba764/model.safetensors"]'
    ),
)


_register(
    replace(
        Model(
            key="whisper-large-v3",
            name="Whisper Large V3",
            cat="Audio",
            color="#2563EB",
            total_params=1543490560,
            active_params=1543490560,
            is_moe=False,
            layers=32,
            num_heads=20,
            kv_heads=20,
            head_dim=64,
            is_mla=False,
            hidden_dim=1280,
            attention_query_heads=20,
            max_context_tokens=448,
            native_precision="bf16",
            native_precision_label="Official FP16 checkpoint; 3.087 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Native checkpoint is FP16, not BF16; both require2bytes/parameter in this planner. Encoder runs50Hz over30s/1500 positions, decoder autoregresses with448 target positions and cross-attention at every decoder layer. Encoder output is not decoder-prefix text tokens: account cross-attention KV separately at2*decoder_layers*encoder_positions*hidden_size*cache_bytes. Do not charge decoder causal prefill across1500 audio vectors.",
            capabilities_override=frozenset(),
            active_weight_params=1543490560,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline ASR",
            tokens_per_second=6.0,
            audio_ms_per_token=166.66666666666666,
            target_delay_ms=30000,
            state_tokens=448,
            source="https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 6.0tokens/s is a workload assumption. Whisper encoder positions enter cross-attentionKV, not causal decoder-prefix prefill; decoder length capped448.",
            audio_encoder_params=636968960,
            audio_tokens_per_step=1,
            audio_attention_layers=32,
            audio_attention_heads=20,
            audio_attention_head_dim=64,
            audio_attention_window=1500,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=50.0,
            audio_embedding_rate=0.0,
            decoder_params=906521600,
            cross_attention=True,
        ),
    ),
    "openai/whisper-large-v3",
    "06f233fe06e710322aca913c1bc4249a0d71fce1",
    "apache-2.0",
    3086981120,
    dtype_counts={"F16": 1543490560},
    source_note=(
        "Sources: "
        '["https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/README.md", '
        '"https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/config.json", '
        '"https://huggingface.co/openai/whisper-large-v3/blob/06f233fe06e710322aca913c1bc4249a0d71fce1/model.safetensors"]'
    ),
)


_register(
    replace(
        Model(
            key="whisper-large-v3-turbo",
            name="Whisper Large V3 Turbo",
            cat="Audio",
            color="#2563EB",
            total_params=808878080,
            active_params=808878080,
            is_moe=False,
            layers=4,
            num_heads=20,
            kv_heads=20,
            head_dim=64,
            is_mla=False,
            hidden_dim=1280,
            attention_query_heads=20,
            max_context_tokens=448,
            native_precision="bf16",
            native_precision_label="Official FP16 checkpoint; 1.618 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Native checkpoint is FP16, not BF16; both require2bytes/parameter in this planner. Encoder runs50Hz over30s/1500 positions, decoder autoregresses with448 target positions and cross-attention at every decoder layer. Encoder output is not decoder-prefix text tokens: account cross-attention KV separately at2*decoder_layers*encoder_positions*hidden_size*cache_bytes. Do not charge decoder causal prefill across1500 audio vectors.",
            capabilities_override=frozenset(),
            active_weight_params=808878080,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline ASR",
            tokens_per_second=6.0,
            audio_ms_per_token=166.66666666666666,
            target_delay_ms=30000,
            state_tokens=448,
            source="https://huggingface.co/openai/whisper-large-v3-turbo/blob/41f01f3fe87f28c78e2fbf8b568835947dd65ed9/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 6.0tokens/s is a workload assumption. Whisper encoder positions enter cross-attentionKV, not causal decoder-prefix prefill; decoder length capped448.",
            audio_encoder_params=636968960,
            audio_tokens_per_step=1,
            audio_attention_layers=32,
            audio_attention_heads=20,
            audio_attention_head_dim=64,
            audio_attention_window=1500,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=50.0,
            audio_embedding_rate=0.0,
            decoder_params=171909120,
            cross_attention=True,
        ),
    ),
    "openai/whisper-large-v3-turbo",
    "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    "mit",
    1617756160,
    dtype_counts={"F16": 808878080},
    source_note=(
        "Sources: "
        '["https://huggingface.co/openai/whisper-large-v3-turbo/blob/41f01f3fe87f28c78e2fbf8b568835947dd65ed9/README.md", '
        '"https://huggingface.co/openai/whisper-large-v3-turbo/blob/41f01f3fe87f28c78e2fbf8b568835947dd65ed9/config.json", '
        '"https://huggingface.co/openai/whisper-large-v3-turbo/blob/41f01f3fe87f28c78e2fbf8b568835947dd65ed9/model.safetensors"]'
    ),
)


_register(
    replace(
        Model(
            key="moss-transcribe-diarize-0.9b",
            name="MOSS Transcribe Diarize 0.9B",
            cat="Audio",
            color="#2563EB",
            total_params=908513280,
            active_params=908513280,
            is_moe=False,
            layers=28,
            num_heads=16,
            kv_heads=8,
            head_dim=128,
            is_mla=False,
            hidden_dim=1024,
            attention_query_heads=16,
            max_context_tokens=131072,
            native_precision="bf16",
            native_precision_label="Official BF16 checkpoint; 1.817 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Processor pads/chunks encoder input to30s but concatenates merged audio embeddings into ONE language-model input; 30s here is representative workload length, not a model maximum. Model card supports90min and actual state must scale with chosen recording duration. 12 text-output tokens/s is an uncalibrated workload assumption for timestamps and speaker tags; plain ASR proxy uses6. Processor inserts numeric time markers every5s in this pinned release (not2s from generic Transformers docs).",
            capabilities_override=frozenset(),
            active_weight_params=908513280,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline ASR",
            tokens_per_second=12.0,
            audio_ms_per_token=83.33333333333333,
            target_delay_ms=30000,
            state_tokens=799,
            source="https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/704aa4a9c304e8520be88901e0d1960158ef5b15/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 12.0tokens/s is a workload assumption. Projector parameters are included in encoder component and charged at encoder frame rate, conservatively overestimating work after frame merging.",
            audio_encoder_params=312463360,
            audio_tokens_per_step=1,
            audio_attention_layers=24,
            audio_attention_heads=16,
            audio_attention_head_dim=64,
            audio_attention_window=1500,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=50.0,
            audio_embedding_rate=12.5,
            decoder_params=596049920,
            cross_attention=False,
        ),
    ),
    "OpenMOSS-Team/MOSS-Transcribe-Diarize",
    "704aa4a9c304e8520be88901e0d1960158ef5b15",
    "apache-2.0",
    1817026560,
    dtype_counts={"BF16": 908513280},
    source_note=(
        "Sources: "
        '["https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/704aa4a9c304e8520be88901e0d1960158ef5b15/README.md", '
        '"https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/704aa4a9c304e8520be88901e0d1960158ef5b15/config.json", '
        '"https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/704aa4a9c304e8520be88901e0d1960158ef5b15/model-00000-of-00001.safetensors", '
        '"https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/blob/704aa4a9c304e8520be88901e0d1960158ef5b15/model.safetensors.index.json"]'
    ),
)


_register(
    replace(
        Model(
            key="ark-asr-0.6b",
            name="ARK ASR 0.6B",
            cat="Audio",
            color="#2563EB",
            total_params=1299463168,
            active_params=1299463168,
            is_moe=False,
            layers=24,
            num_heads=14,
            kv_heads=2,
            head_dim=64,
            is_mla=False,
            hidden_dim=896,
            attention_query_heads=14,
            max_context_tokens=32768,
            native_precision="bf16",
            native_precision_label="Official BF16 checkpoint; 2.599 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Processor implements Whisper conv downsample2 and frame merge4:50Hz encoder /12.5Hz decoder acoustic prefix. Model includes modified Whisper encoder only, despite full Whisper decoder fields present in nested config. 0.6B stored config has use_cache=false; cached-decoder capacity requires runtime override and validation, otherwise full decoder recomputation costs more. Both files serialize distinct embedding and lm_head tensors despite tie_word_embeddings=true; retain artifact count and disclose possible runtime tying.",
            capabilities_override=frozenset(),
            active_weight_params=1299463168,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline ASR",
            tokens_per_second=6.0,
            audio_ms_per_token=166.66666666666666,
            target_delay_ms=30000,
            state_tokens=619,
            source="https://huggingface.co/Edge0/ARK-ASR-0.6B/blob/45776b56d58cdfb2e2eb632f7e110f38684633e0/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 6.0tokens/s is a workload assumption. Projector parameters are included in encoder component and charged at encoder frame rate, conservatively overestimating work after frame merging.",
            audio_encoder_params=647752320,
            audio_tokens_per_step=1,
            audio_attention_layers=32,
            audio_attention_heads=20,
            audio_attention_head_dim=64,
            audio_attention_window=1500,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=50.0,
            audio_embedding_rate=12.5,
            decoder_params=651710848,
            cross_attention=False,
        ),
    ),
    "Edge0/ARK-ASR-0.6B",
    "45776b56d58cdfb2e2eb632f7e110f38684633e0",
    "apache-2.0",
    2598926336,
    dtype_counts={"BF16": 1299463168},
    source_note=(
        "Sources: "
        '["https://huggingface.co/Edge0/ARK-ASR-0.6B/blob/45776b56d58cdfb2e2eb632f7e110f38684633e0/README.md", '
        '"https://huggingface.co/Edge0/ARK-ASR-0.6B/blob/45776b56d58cdfb2e2eb632f7e110f38684633e0/config.json", '
        '"https://huggingface.co/Edge0/ARK-ASR-0.6B/blob/45776b56d58cdfb2e2eb632f7e110f38684633e0/model.safetensors"]'
    ),
)


_register(
    replace(
        Model(
            key="ark-asr-3b",
            name="ARK ASR 3B",
            cat="Audio",
            color="#2563EB",
            total_params=4063438848,
            active_params=4063438848,
            is_moe=False,
            layers=36,
            num_heads=16,
            kv_heads=2,
            head_dim=128,
            is_mla=False,
            hidden_dim=2048,
            attention_query_heads=16,
            max_context_tokens=32768,
            native_precision="bf16",
            native_precision_label="Official BF16 checkpoint; 8.127 GB",
            native_precision_note="Native tensor payload exact from pinned safetensors headers; FP8/FP4 are conversion estimates, not verified official artifacts.",
            architecture_note="Processor implements Whisper conv downsample2 and frame merge4:50Hz encoder /12.5Hz decoder acoustic prefix. Model includes modified Whisper encoder only, despite full Whisper decoder fields present in nested config. 0.6B stored config has use_cache=false; cached-decoder capacity requires runtime override and validation, otherwise full decoder recomputation costs more. Both files serialize distinct embedding and lm_head tensors despite tie_word_embeddings=true; retain artifact count and disclose possible runtime tying.",
            capabilities_override=frozenset(),
            active_weight_params=4063438848,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline ASR",
            tokens_per_second=6.0,
            audio_ms_per_token=166.66666666666666,
            target_delay_ms=30000,
            state_tokens=619,
            source="https://huggingface.co/Edge0/ARK-ASR-3B/blob/1e28271b79edc97635783bea65abc89195a09ed3/config.json",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 6.0tokens/s is a workload assumption. Projector parameters are included in encoder component and charged at encoder frame rate, conservatively overestimating work after frame merging.",
            audio_encoder_params=666335232,
            audio_tokens_per_step=1,
            audio_attention_layers=32,
            audio_attention_heads=20,
            audio_attention_head_dim=64,
            audio_attention_window=1500,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=50.0,
            audio_embedding_rate=12.5,
            decoder_params=3397103616,
            cross_attention=False,
        ),
    ),
    "Edge0/ARK-ASR-3B",
    "1e28271b79edc97635783bea65abc89195a09ed3",
    "apache-2.0",
    8126877696,
    dtype_counts={"BF16": 4063438848},
    source_note=(
        "Sources: "
        '["https://huggingface.co/Edge0/ARK-ASR-3B/blob/1e28271b79edc97635783bea65abc89195a09ed3/README.md", '
        '"https://huggingface.co/Edge0/ARK-ASR-3B/blob/1e28271b79edc97635783bea65abc89195a09ed3/config.json", '
        '"https://huggingface.co/Edge0/ARK-ASR-3B/blob/1e28271b79edc97635783bea65abc89195a09ed3/model-00001-of-00002.safetensors", '
        '"https://huggingface.co/Edge0/ARK-ASR-3B/blob/1e28271b79edc97635783bea65abc89195a09ed3/model-00002-of-00002.safetensors", '
        '"https://huggingface.co/Edge0/ARK-ASR-3B/blob/1e28271b79edc97635783bea65abc89195a09ed3/model.safetensors.index.json"]'
    ),
)


_register(
    replace(
        Model(
            key="meta-omniasr-ctc-300m-v2",
            name="Meta Omnilingual ASR CTC300M v2",
            cat="Audio",
            color="#0866FF",
            total_params=325982896,
            active_params=325982896,
            is_moe=False,
            layers=24,
            num_heads=16,
            kv_heads=16,
            head_dim=64,
            is_mla=False,
            hidden_dim=1024,
            attention_query_heads=16,
            max_context_tokens=2000,
            native_precision="bf16",
            native_precision_label="FP32 checkpoint · BF16 runtime conversion",
            native_precision_note="Exact v2 .pt FloatStorage counts from checkpoint ZIP data.pkl metadata; README table totals are stale. Native artifactFP32; BF16 resident bytes are explicit runtime conversion estimate at2bytes/parameter, not released artifact format. Encoder outputsapproximately50Hz from wav2vec2 stride320 over16kHz audio; 40s chunk cap. Exact per-stage convolution FLOPs are not decomposed.",
            architecture_note="Exact v2 .pt FloatStorage counts from checkpoint ZIP data.pkl metadata; README table totals are stale. Native artifactFP32; BF16 resident bytes are explicit runtime conversion estimate at2bytes/parameter, not released artifact format. Encoder outputsapproximately50Hz from wav2vec2 stride320 over16kHz audio; 40s chunk cap. Exact per-stage convolution FLOPs are not decomposed.",
            attention_layers=0,
            kv_layers=0,
            native_runtime_weight_bytes=651965792,
            capabilities_override=frozenset(),
            active_weight_params=325982896,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline Multilingual ASR",
            tokens_per_second=50.0,
            audio_ms_per_token=20.0,
            target_delay_ms=30000,
            state_tokens=1,
            source="https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/src/omnilingual_asr/models/wav2vec2_llama/config.py",
            note="Pinned v2 checkpoint metadata and exact storage. Pure CTC encoder; no autoregressive decoder or transcriptKV.30s reference audio at50 encoder frames/s. Throughput is a closed-form proxy. Native weightsFP32; BF16 memory is an explicit runtime conversion. README table v2 parameter counts are stale; ZIP metadata-derived totals used.",
            audio_encoder_params=325982896,
            audio_attention_layers=24,
            audio_attention_heads=16,
            audio_attention_head_dim=64,
            audio_attention_window=1500,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=50.0,
            audio_embedding_rate=0,
            decoder_params=0,
            cross_attention=False,
            audio_tokens_per_step=1,
        ),
    ),
    "facebookresearch/omnilingual-asr",
    "81f51e224ce9e74b02cc2a3eaf21b2d91d743455",
    "Apache-2.0",
    1303931584,
    dtype_counts={"F32": 325982896},
    source_note=(
        "Sources: "
        '["https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/src/omnilingual_asr/models/wav2vec2_llama/config.py", '
        '"https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/src/omnilingual_asr/cards/models/rc_models_v2.yaml", '
        '"https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/README.md", '
        '"https://dl.fbaipublicfiles.com/mms/omniASR-CTC-300M-v2.pt"]'
    ),
    active_bpp=2.0,
    container="pytorch",
)


_register(
    replace(
        Model(
            key="meta-omniasr-llm-7b-v2",
            name="Meta Omnilingual ASR LLM7B v2",
            cat="Audio",
            color="#0866FF",
            total_params=7804940928,
            active_params=7804940928,
            is_moe=False,
            layers=12,
            num_heads=8,
            kv_heads=8,
            head_dim=512,
            is_mla=False,
            hidden_dim=4096,
            attention_query_heads=8,
            max_context_tokens=8192,
            native_precision="bf16",
            native_precision_label="FP32 checkpoint · BF16 runtime conversion",
            native_precision_note="Exact v2 .pt FloatStorage counts from checkpoint ZIP data.pkl metadata; README table totals are stale. Native artifactFP32; BF16 resident bytes are explicit runtime conversion estimate at2bytes/parameter, not released artifact format. Encoder outputsapproximately50Hz from wav2vec2 stride320 over16kHz audio; 40s chunk cap. Exact per-stage convolution FLOPs are not decomposed.",
            architecture_note="Exact v2 .pt FloatStorage counts from checkpoint ZIP data.pkl metadata; README table totals are stale. Native artifactFP32; BF16 resident bytes are explicit runtime conversion estimate at2bytes/parameter, not released artifact format. Encoder outputsapproximately50Hz from wav2vec2 stride320 over16kHz audio; 40s chunk cap. Exact per-stage convolution FLOPs are not decomposed.",
            native_runtime_weight_bytes=15609881856,
            capabilities_override=frozenset(),
            active_weight_params=7804940928,
        ),
        realtime_profile=RealtimeProfile(
            label="Offline Multilingual ASR",
            tokens_per_second=6.0,
            audio_ms_per_token=166.66666666666666,
            target_delay_ms=30000,
            state_tokens=1744,
            source="https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/src/omnilingual_asr/models/wav2vec2_llama/config.py",
            note="Pinned checkpoint metadata and exact storage; throughput is a closed-form proxy, not a benchmark. Uses30s representative audio; transcript demand 6.0tokens/s is a workload assumption. Projector parameters are included in encoder component and charged at encoder frame rate, conservatively overestimating work after frame merging. Native weightsFP32; BF16 memory is an explicit runtime conversion. README table v2 parameter counts are stale; ZIP metadata-derived totals used.",
            audio_encoder_params=6493074048,
            audio_attention_layers=128,
            audio_attention_heads=16,
            audio_attention_head_dim=128,
            audio_attention_window=1500,
            streaming=False,
            audio_chunk_seconds=30.0,
            audio_frame_rate=50.0,
            audio_embedding_rate=50.0,
            decoder_params=1311866880,
            cross_attention=False,
            audio_tokens_per_step=1,
        ),
    ),
    "facebookresearch/omnilingual-asr",
    "81f51e224ce9e74b02cc2a3eaf21b2d91d743455",
    "Apache-2.0",
    31219763712,
    dtype_counts={"F32": 7804940928},
    source_note=(
        "Sources: "
        '["https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/src/omnilingual_asr/models/wav2vec2_llama/config.py", '
        '"https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/src/omnilingual_asr/cards/models/rc_models_v2.yaml", '
        '"https://github.com/facebookresearch/omnilingual-asr/blob/81f51e224ce9e74b02cc2a3eaf21b2d91d743455/README.md", '
        '"https://dl.fbaipublicfiles.com/mms/omniASR-LLM-7B-v2.pt"]'
    ),
    active_bpp=2.0,
    container="pytorch",
)


_register(
    Model(
        key="minimax-m3.1-flash",
        name="MiniMax M3.1 Flash 428B-A23B",
        cat="MiniMax",
        color="#537C88",
        total_params=427051937408,
        active_params=23000000000.0,
        is_moe=True,
        layers=60,
        num_heads=64,
        kv_heads=4,
        head_dim=128,
        is_mla=False,
        hidden_dim=6144,
        max_context_tokens=1000000,
        sparse_attention_top_k=2048,
        sparse_indexer_heads=4,
        sparse_indexer_head_dim=128,
        sparse_indexer_layers=60,
        moe_intermediate_dim=3072,
        moe_routed_experts=128,
        moe_active_experts=4,
        moe_shared_experts=1,
        native_precision="nvfp4",
        attention_label="All-layer MSA top16x128 blocks; NVFP4 experts + MXFP8 attention",
        architecture_note="428B/23B are rounded publisher counts. Header reconstructed target parameters427051937408 excluding quant scales/clip buffers; DSpark separate1958493697params/2301852674bytes. Main checkpoint is hybrid NVFP4 routed experts, MXFP8 other linears, BF16 vision/embed/head and FP32 scales. Use exact mixed storage, never generic FP4-all. Sparse cache still stores full-context KV despite top2048 reads. All60 layers sparse; earlier3dense layers refer FFN only. Image/video encoder work not simulated by text scenario. Native attention MXFP8 execution is conservatively charged as BF16; active expert share uses 57 routed MoE layers and publisher-rounded active parameters.",
        capabilities_override=frozenset({"images", "tools", "reasoning", "ctx_128k"}),
    ),
    "MiniMaxAI/MiniMax-M3.1-Flash",
    "262ae6830934f3512211081b8a3f16425b93a239",
    "minimax-community",
    250103411200,
    dtype_counts={"F32": 46382976, "BF16": 3323222528, "F8_E4M3": 36380344320, "U8": 206891089920},
    storage_evidence="Pinned safetensors data_offsets headers; excludes separately provisioned drafter",
    compute_shares={"nvfp4": 0.561307291826087, "bf16": 0.43869270817391304},
    active_bpp=1.193120768,
)


_register(
    Model(
        key="nanbeige43-33b",
        name="Nanbeige 4.3 33B",
        cat="Nanbeige",
        color="#537C88",
        total_params=33118977024,
        active_params=33118977024 - 166_912 * 7168,
        is_moe=False,
        layers=52,
        num_heads=56,
        kv_heads=8,
        head_dim=128,
        is_mla=False,
        hidden_dim=7168,
        max_context_tokens=524288,
        architecture_note="Pinned release config and tensor inventory. Speculative speedup is uncalibrated.",
        capabilities_override=frozenset({"tools", "reasoning", "ctx_128k"}),
        active_weight_params=33118977024 - 166_911 * 7168,
    ),
    "Nanbeige/Nanbeige4.3-33B",
    "84c54883993f9053b058f95ddc8f591b203e92bf",
    "apache-2.0",
    66237954048,
    dtype_counts={"BF16": 33118977024},
    storage_evidence="pinned tensor payload bytes",
    compute_shares={"bf16": 1.0},
    active_bpp=None,
)


_register(
    Model(
        key="nemotron35-bolt-e4b",
        name="Nemotron 3.5 Bolt E4B",
        cat="Nemotron",
        color="#537C88",
        total_params=7996156490,
        active_params=4000000000.0,
        is_moe=False,
        layers=42,
        num_heads=8,
        kv_heads=2,
        head_dim=512,
        is_mla=False,
        hidden_dim=2560,
        max_context_tokens=65536,
        attention_layers=42,
        local_attention_layers=35,
        local_attention_window=512,
        local_attention_heads=8,
        local_attention_head_dim=256,
        local_kv_heads=2,
        local_kv_head_dim=256,
        global_kv_heads=2,
        global_head_dim=512,
        kv_layers=24,
        local_kv_layers=20,
        conditional_memory_params=2818572288,
        conditional_memory_weight_bytes=5637144576,
        attention_label="35 SWA512 + 7 global; 24 KV producers (20local/4global); PLE table",
        architecture_note="BF16 includes audio/vision encoder tensors although released capability card says text only. Header logical7.996B incl3.49B tokenlookup/PLE; publisher4B is effective compute convention, not resident model. 18sharedKV layers refer consumers;24producers20local+4global. No vision/audio capability toggle until official release supports them. GGUF artifact drops towers and stores PLEtableQ8; full6.18GB checkpoint requires offload to approach4GB GPU envelope.",
        capabilities_override=frozenset({"tools", "reasoning"}),
        active_weight_params=4000000000.0,
    ),
    "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
    "45cdd367821cb229f1484dfa665954f738f710dc",
    "openmdw-1.1",
    15992314836,
    dtype_counts={"BF16": 7996157418},
    storage_evidence="Rechecked 2026-12-18 at the public replacement revision, including frozen shared KV and 928 BF16 calibration scalars.",
    source_note="The previous revision was unavailable. The replacement agrees in bytes, but historical tensor equivalence is unverified.",
    captured_at="2026-12-18",
    compute_shares={"bf16": 1.0},
    active_bpp=2.0,
)


_register(
    Model(
        key="gpt-oss-20b",
        name="gpt-oss-20b",
        cat="OpenAI",
        color="#537C88",
        total_params=20914757184,
        active_params=3600000000.0,
        is_moe=True,
        layers=24,
        num_heads=64,
        kv_heads=8,
        head_dim=64,
        is_mla=False,
        hidden_dim=2880,
        max_context_tokens=131072,
        local_attention_layers=12,
        local_attention_window=128,
        moe_routed_experts=32,
        moe_active_experts=4,
        native_precision="mxfp4",
        attention_label="Alternating SWA128/full GQA; attention sinks; MXFP4 experts",
        architecture_note="MXFP4 blocks+E8M0scales in U8; API U8 parameters are expandedlogical and MUST NOT be used as storedformatcounts. Header U810152345600 exact. Attention retainedBF16. Cache staysBF16 in default recommendation independent ofweightprecision. Active3.6B is publisher nominal. Active MXFP4 operator share derives from routed-expert geometry divided by publisher-rounded active parameters; other operators conservatively BF16.",
        capabilities_override=frozenset({"tools", "reasoning", "ctx_128k"}),
    ),
    "openai/gpt-oss-20b",
    "6cee5e81ee83917806bbde320786a8fb61efebee",
    "apache-2.0",
    13761264768,
    dtype_counts={"BF16": 1804459584, "U8": 10152345600},
    storage_evidence="Pinned safetensors data_offsets headers; excludes separately provisioned drafter",
    compute_shares={"mxfp4": 0.663552, "bf16": 0.33644799999999997},
    active_bpp=1.0254079999999999,
)


_register(
    Model(
        key="gpt-oss-120b",
        name="gpt-oss-120b",
        cat="OpenAI",
        color="#537C88",
        total_params=116829156672,
        active_params=5100000000.0,
        is_moe=True,
        layers=36,
        num_heads=64,
        kv_heads=8,
        head_dim=64,
        is_mla=False,
        hidden_dim=2880,
        max_context_tokens=131072,
        local_attention_layers=18,
        local_attention_window=128,
        moe_routed_experts=128,
        moe_active_experts=4,
        native_precision="mxfp4",
        attention_label="Alternating SWA128/full GQA; attention sinks; MXFP4 experts",
        architecture_note="MXFP4 blocks+E8M0scales in U8; API U8 parameters are expandedlogical and MUST NOT be used as storedformatcounts. Header U860914073600 exact. Attention retainedBF16. Cache staysBF16 in default recommendation independent ofweightprecision. Active5.1B is publisher nominal. Active MXFP4 operator share derives from routed-expert geometry divided by publisher-rounded active parameters; other operators conservatively BF16.",
        capabilities_override=frozenset({"tools", "reasoning", "ctx_128k"}),
    ),
    "openai/gpt-oss-120b",
    "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
    "apache-2.0",
    65248815744,
    dtype_counts={"BF16": 2167371072, "U8": 60914073600},
    storage_evidence="Pinned safetensors data_offsets headers; excludes separately provisioned drafter",
    compute_shares={"mxfp4": 0.7025844705882353, "bf16": 0.29741552941176475},
    active_bpp=0.9680790588235295,
)


_register(
    Model(
        key="recursive-flint-40b-a2.5b",
        name="Recursive Flint 40B-A2.5B",
        cat="Recursive",
        color="#537C88",
        total_params=39785287456,
        active_params=2500000000.0,
        is_moe=True,
        layers=49,
        num_heads=32,
        kv_heads=4,
        head_dim=128,
        is_mla=False,
        hidden_dim=2048,
        max_context_tokens=262144,
        local_attention_layers=35,
        local_attention_window=513,
        moe_intermediate_dim=512,
        moe_routed_experts=256,
        moe_active_experts=6,
        moe_shared_experts=1,
        attention_label="35 SWA 513 + 14 full; 2 dense + 47 MoE layers",
        architecture_note="Exact BF16total39785287456, publisher39.8B/~2.5Bactive. Shared expert is1024wide versus512routedexpertwidth, so moe_shared_experts=1 metadata alone does not encode exact FFNactive count (active_params nominal separately does). Context256Kcheckpoint, blog512K ceiling. SWAwindow513 includes currenttoken.",
        capabilities_override=frozenset({"tools", "reasoning", "ctx_128k"}),
    ),
    "RecursiveSI/flint",
    "2a247be0c0aec895ccb0ac7ca92229ec6df37288",
    "apache-2.0",
    79570574912,
    dtype_counts={"BF16": 39785287456},
    storage_evidence="pinned tensor payload bytes",
    compute_shares={"bf16": 1.0},
    active_bpp=None,
)


# 2026-12-18. Subtract untouched expert matrices (E4M3 + one FP32
# scale per 128x128 block) and all but one BF16 input row. The untied output
# projection stays active. Ling 3.2 adds a vision tower to the same text path.
LING_TEXT_READ_BYTES = (
    565_541_421_184 - 68 * (512 - 8) * 3 * 4096 * 1280 * (1 + 4 / 128**2) - (157_184 - 1) * 4096 * 2
)
_KOLIBRI_TEXT_READ_BYTES = (
    78_827_029_120 - 50 * (384 - 6) * 3 * 2560 * 512 * (1 + 4 / 128**2) - (128_000 - 1) * 2560 * 2
)


_register(
    Model(
        key="kolibri-1-78b-a3.46b",
        name="Kolibri 1 78B-A3.46B",
        cat="Aleph Alpha",
        color="#537C88",
        total_params=78103074560,
        active_params=3457573120,
        is_moe=True,
        layers=50,
        num_heads=48,
        kv_heads=4,
        head_dim=128,
        is_mla=False,
        hidden_dim=2560,
        max_context_tokens=262144,
        local_attention_layers=40,
        local_attention_window=513,
        moe_intermediate_dim=512,
        moe_routed_experts=384,
        moe_active_experts=6,
        moe_shared_experts=1,
        native_precision="fp8",
        attention_label="40 SWA 513 + 10 full; config262K, card1M ceiling",
        architecture_note="Exact logical78103074560 total3457573120active. FP8 weights78827029120bytes; card1M ceiling but pinnedconfig262144 and recommended262144. Use256K. BF16 operator roofline is a conservative throughput proxy pending runtime calibration; FP8 checkpoint storage is exact.",
        capabilities_override=frozenset({"tools", "reasoning", "ctx_128k"}),
    ),
    "Aleph-Alpha/Kolibri-1",
    "5bb7075ba22db733e3834b1c71d2245537cc14ed",
    "apache-2.0",
    78827029120,
    dtype_counts={"F32": 4724000, "BF16": 705058560, "F8_E4M3": 77398016000},
    storage_evidence="Pinned safetensors data_offsets headers; excludes separately provisioned drafter",
    compute_shares={"bf16": 1.0},
    active_bpp=_KOLIBRI_TEXT_READ_BYTES / 3_457_573_120,
)


_register(
    Model(
        key="apertus15-8b",
        name="Apertus 1.5 8B",
        cat="Apertus",
        color="#537C88",
        total_params=8903547555,
        active_params=8609083456 - 266_752 * 4096,
        is_moe=False,
        layers=32,
        num_heads=32,
        kv_heads=8,
        head_dim=128,
        is_mla=False,
        hidden_dim=4096,
        max_context_tokens=262144,
        attention_label="Dense GQA; early-fusion image/audio tokens; FP32 tokenizers",
        architecture_note="Exact official config/index Gitblobs verified identical with ungated mirror. Actual LMparams8.609B/71.711B due expanded266752 input vocabulary; outputvocab131072. Resident FP32 tokenizers294464099params add1177856396bytes. Audio40tokens/s, nativeimage/audio→text; multimodal preprocessing compute not represented by text-only throughput. Officialruntime forks required; capabilities thinking andtooluse are individually supported but officialcard warns against combining them.",
        capabilities_override=frozenset({"reasoning", "images", "ctx_128k", "tools", "audio"}),
        active_weight_params=8609083456 - 266_751 * 4096,
    ),
    "swiss-ai/Apertus-v1.5-8B",
    "0be762a6a58dad2a3b3f71b2e0f46d34339fa836",
    "apache-2.0",
    18396023436,
    # The gated index exceeds public dtype totals by 4 bytes per layer.
    # Preserve the residual as opaque bytes until the buffer dtype is confirmed.
    dtype_counts={"BF16": 8609083456, "F32": 294464099, "U8": 32 * 4},
    storage_evidence="Pinned index and public dtype counts. U8 denotes unclassified residual bytes, 4 per layer.",
    compute_shares={"bf16": 1.0},
    active_bpp=2.0,
)


_register(
    Model(
        key="apertus15-70b",
        name="Apertus 1.5 70B",
        cat="Apertus",
        color="#537C88",
        total_params=72005819139,
        active_params=71711355040 - 266_752 * 8192,
        is_moe=False,
        layers=80,
        num_heads=64,
        kv_heads=8,
        head_dim=128,
        is_mla=False,
        hidden_dim=8192,
        max_context_tokens=262144,
        attention_label="Dense GQA; early-fusion image/audio tokens; FP32 tokenizers",
        architecture_note="Exact official config/index Gitblobs verified identical with ungated mirror. Actual LMparams8.609B/71.711B due expanded266752 input vocabulary; outputvocab131072. Resident FP32 tokenizers294464099params add1177856396bytes. Audio40tokens/s, nativeimage/audio→text; multimodal preprocessing compute not represented by text-only throughput. Officialruntime forks required; capabilities thinking andtooluse are individually supported but officialcard warns against combining them.",
        capabilities_override=frozenset({"reasoning", "images", "ctx_128k", "tools", "audio"}),
        active_weight_params=71711355040 - 266_751 * 8192,
    ),
    "swiss-ai/Apertus-v1.5-70B",
    "18af3fe329469e7ed0060e82dc0229bdb99a3af0",
    "apache-2.0",
    144600566796,
    # The gated index exceeds public dtype totals by 4 bytes per layer.
    # Preserve the residual as opaque bytes until the buffer dtype is confirmed.
    dtype_counts={"BF16": 71711355040, "F32": 294464099, "U8": 80 * 4},
    storage_evidence="Pinned index and public dtype counts. U8 denotes unclassified residual bytes, 4 per layer.",
    compute_shares={"bf16": 1.0},
    active_bpp=2.0,
)


_register(
    Model(
        key="ling31-flash-560b-a25b",
        name="Ling 3.1 Flash 560B-A25B",
        cat="Ling",
        color="#537C88",
        total_params=563946483520,
        active_params=25000000000.0,
        is_moe=True,
        layers=72,
        num_heads=64,
        kv_heads=64,
        head_dim=192,
        is_mla=True,
        hidden_dim=4096,
        max_context_tokens=262144,
        mla_kv_dim=512,
        mla_rope_dim=64,
        attention_value_head_dim=128,
        attention_layers=9,
        kv_layers=9,
        linear_attention_layers=63,
        linear_attention_heads=64,
        linear_attention_head_dim=128,
        linear_attention_k_heads=64,
        linear_attention_k_head_dim=128,
        linear_attention_conv_kernel=4,
        moe_intermediate_dim=1280,
        moe_routed_experts=512,
        moe_active_experts=8,
        moe_shared_experts=1,
        native_precision="fp8",
        recurrent_precision="fp32",
        attention_label="63 KDA + 9 gated MLA; config262K, card1M ceiling",
        architecture_note="560B/25B publisher nominal; header target logical563946483520, separate MTP8174197248params/8211859968bytes. Exact target profile565541421184bytes excludes layer72 drafter; allrepo573753281152 includes drafter. Card1M vs pinned max_position_embeddings262144; recommend262144 unless explicit extension validated. KDA64heads128dim kernel4, FP32 state conservative runtime prior. MLA512latent+64RoPE, QK192/V128. BF16 operator roofline is a conservative throughput proxy pending runtime calibration; FP8 checkpoint storage is exact.",
        capabilities_override=frozenset({"tools", "reasoning", "ctx_128k"}),
    ),
    "inclusionAI/Ling-3.1-flash",
    "276cca72bbd8b95693032848bfd638460b529b8b",
    "mit",
    565541421184,
    dtype_counts={"F8_E4M3": 562489982976, "F32": 34886752, "BF16": 1455945600},
    storage_evidence="Pinned safetensors data_offsets headers; excludes separately provisioned drafter",
    compute_shares={"bf16": 1.0},
    active_bpp=LING_TEXT_READ_BYTES / 25e9,
)


_register(
    Model(
        key="dory1-4b-2loop",
        name="Nemotron Labs Dory 1.0 4B (2 loops)",
        cat="Nemotron",
        color="#537C88",
        total_params=3975229440,
        active_params=3975229440,
        is_moe=False,
        layers=56,
        num_heads=16,
        kv_heads=4,
        head_dim=256,
        is_mla=False,
        hidden_dim=2560,
        max_context_tokens=262144,
        parameter_passes=1.4617496895977908,
        attention_layers=56,
        kv_layers=56,
        local_attention_layers=42,
        local_kv_layers=42,
        local_attention_window=1024,
        native_precision="fp8",
        attention_label="2 loops/per-loop KV; 56 executed blocks, 36 stored;42SWA1024+14full",
        architecture_note="2loop per_loop default. Physical36blocks,56logical executedblocks. parameter_passes exact additional recurrent params but gates/norm/reinjection overhead approximate. Read scaling from parameter_passes is conservative versus exact recurrent mixedbytes. W8A16 runtime usesBF16 arithmetic. vLLMPR60149 and llama.cppPR30306, not stable releases. Lastloop optimization uncredited; no global quality/token-efficiency claim from vendor averages. Repeated weight-read multiplier is a conservative parameter-weighted proxy; loop overhead and kernel scheduling are not benchmarked.",
        capabilities_override=frozenset({"tools", "reasoning", "ctx_128k"}),
        active_weight_params=3975229440,
    ),
    "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8",
    "bba10abb88a8940f85bb9ef2ae6814b156142ab4",
    "openmdw-1.1",
    4750663680,
    dtype_counts={"BF16": 672215040, "F8_E4M3": 3303014400, "U8": 103219200},
    storage_evidence="Pinned safetensors data_offsets headers; excludes separately provisioned drafter",
    compute_shares={"bf16": 1.0},
    active_bpp=None,
)


_bolt_q4 = _artifact_profile(
    model_key="nemotron35-bolt-e4b",
    precision_key="mxfp4",
    label="Official Q4_K_M text export (6.18 GB)",
    source_repo="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB",
    source_revision="f42033d1f1cbbb6c01610ee05d33644e7a611f49",
    total_weight_bytes=6_180_446_624,
    compute_precision_shares={"bf16": 1.0},
    quantized=("Q4_K linears; Q6_K FFN down; Q8_0 token tables",),
    retained=("BF16 per-layer projections; full selected artifact resident",),
    notes="Official text-only GGUF drops vision/audio towers. Full 6.18 GB residency; "
    "the advertised 4 GB envelope requires table offload/workload assumptions, "
    "which are not credited. W4A16 BF16 arithmetic is an uncalibrated proxy.",
    quant_algo="GGUF Q4_K_M",
    kv_cache_format="BF16",
    container="gguf",
    scheme=QuantizationScheme("Q4_K_M/Q6_K/Q8_0", (256,), "GGUF block scales"),
    storage_evidence="Pinned Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf file bytes, excluding mmproj and draft",
    captured_at="2026-12-18",
)
CHECKPOINTS[_bolt_q4[0]] = _bolt_q4[1]
