"""Model, workload-profile, and quantization-profile domain types."""

import math
from dataclasses import dataclass, replace

from .model_archive import ARCHIVED_MODELS
from .specs import (
    PRECISION_SPECS,
    QuantizationProfile,
    QuantizationScheme,
    WeightComponent,
    WeightMemory,
    bytes_per_param,
    kv_cache_bytes_per_elem,
    normalize_precision,
)


@dataclass(frozen=True)
class RealtimeProfile:
    label: str
    tokens_per_second: float
    audio_ms_per_token: float
    target_delay_ms: int
    state_tokens: int
    source: str
    note: str
    audio_encoder_params: float = 0.0
    audio_tokens_per_step: int = 1
    audio_attention_layers: int = 0
    audio_attention_heads: int = 0
    audio_attention_head_dim: int = 0
    audio_attention_window: int = 0
    streaming: bool = True
    # Explicit chunk roofline for encoder-only / encoder-decoder ASR. Zero keeps
    # the legacy streaming-token estimator. Rates are positions per audio second.
    audio_chunk_seconds: float = 0.0
    audio_frame_rate: float = 0.0
    audio_embedding_rate: float = 0.0
    decoder_params: float = 0.0
    cross_attention: bool = False
    audio_replay_factor: float = 1.0
    prefill_replay_factor: float = 1.0
    # (parameter-equivalent work, input frames/s, attention layers), before subsampling.
    audio_encoder_stages: tuple[tuple[float, float, int], ...] = ()


@dataclass(frozen=True)
class DecisionProfile:
    """Single-forward classification; the input includes questions and options."""

    max_sequence_length: int
    source: str
    note: str
    causal_attention: bool = True
    task_primitives: tuple[str, ...] = ("choice",)
    forward_per_question: bool = False
    min_options: int = 2
    max_options: int = 0


DECISION_PROFILES: dict[str, DecisionProfile] = {}


@dataclass(frozen=True)
class EmbeddingProfile:
    label: str
    kind: str  # "single", "late", or "hybrid"
    output_dim: int
    max_sequence_length: int
    source: str
    note: str
    late_interaction_dim: int = 0
    query_length: int = 0
    document_length: int = 0
    vector_bytes_per_elem: float = 4.0
    storage_format: str = "FP32"
    pooling: str = ""
    causal_attention: bool = False
    # Explicit workload chunk-size assumption for one full-document contextual pass.
    contextual_chunk_tokens: int = 0

    @property
    def supports_single_vector(self) -> bool:
        return self.kind in {"single", "hybrid"}

    @property
    def supports_late_interaction(self) -> bool:
        return self.kind in {"late", "hybrid"}

    @property
    def mode_label(self) -> str:
        if self.contextual_chunk_tokens > 0:
            return "contextual chunk vectors"
        if self.kind == "hybrid":
            return "single-vector + late interaction"
        if self.kind == "late":
            return "late interaction"
        return "single-vector"


# Speculative decoding.  A SpeculativeProfile describes one drafter that can run
# against a model: a native MTP head trained into the checkpoint, an attachable
# speculator (EAGLE-3 / DFlash), or a training-free n-gram proposer.
# acceptance_alpha is the per-token acceptance probability; the planner derives the
# acceptance length with the chain formula tau = (1 - a^(k+1)) / (1 - a).  Real
# drafters verify trees or blocks rather than chains, so alpha is fitted to
# reproduce the measured acceptance length at default_k — extrapolating to other k
# with the chain formula is a documented conservative approximation.
SPEC_METHODS: tuple[str, ...] = (
    "mtp",
    "eagle3",
    "dflash",
    "dspark",
    "dspine",
    "draft_model",
    "ngram",
)


@dataclass(frozen=True)
class SpeculativeProfile:
    label: str
    method: str  # one of SPEC_METHODS
    draft_params: float  # drafter weight footprint read per draft pass; 0 for ngram
    draft_layers: int  # draft KV layers; 0 for ngram
    parallel_draft: bool  # True: whole block in one pass (DFlash); False: k autoregressive passes
    default_k: int  # default number of speculative tokens per cycle
    acceptance_alpha: (
        float  # per-token acceptance probability, fitted to measured acceptance length
    )
    kv_overhead: float  # draft KV cache as a fraction of target KV bytes per token
    source: str
    note: str
    # Attached draft checkpoints keep their own storage precision. Native MTP
    # modules may leave this at zero to inherit the target checkpoint format.
    exact_weight_bytes: float = 0.0
    # MoE draft modules have many resident expert parameters but activate only
    # a subset per token. Zero means the resident count is also the active count.
    active_params: float = 0.0
    # Empty preserves the generic 1..32 planner range. Non-empty profiles encode
    # the only depths that are supported or calibrated well enough for Auto mode.
    supported_ks: tuple[int, ...] = ()
    # Optional per-depth alpha fits prevent extrapolating one measured accept
    # length across structurally different draft depths.
    acceptance_alpha_by_k: tuple[tuple[int, float], ...] = ()
    # Exact resident bytes by target precision for mixed-format native draft
    # modules. This avoids scaling a measured FP8 artifact with average model BPP.
    exact_weight_bytes_by_precision: tuple[tuple[str, float], ...] = ()
    # Optional measured prefix survival, indexed by proposed candidate count.
    # Each curve excludes the anchor and includes P(first j candidates survive).
    prefix_survival_by_k: tuple[tuple[int, tuple[float, ...]], ...] = ()
    # Fixed parallel backbone width; zero preserves legacy variable-width drafting.
    proposed_tokens: int = 0
    # Runtime-specific anchor work, separate from verified candidate positions.
    verify_anchor_positions: int = 0
    draft_extra_seconds: float = 0.0
    draft_compute_precision: str = ""
    draft_kv_heads: int = 0
    draft_head_dim: int = 0
    draft_kv_bytes: float = 2.0
    draft_window: int = 0


def _mtp_profile(
    alpha: float,
    active_params: float,
    default_k: int,
    source: str,
    note: str,
    exact_weight_bytes: float = 0.0,
    resident_params: float = 0.0,
    draft_layers: int = 1,
    supported_ks: tuple[int, ...] = (),
    acceptance_alpha_by_k: tuple[tuple[int, float], ...] = (),
    label: str = "Native MTP",
    exact_weight_bytes_by_precision: tuple[tuple[str, float], ...] = (),
) -> SpeculativeProfile:
    resident_params = resident_params or active_params
    return SpeculativeProfile(
        label,
        "mtp",
        resident_params,
        draft_layers,
        False,
        default_k,
        alpha,
        0.03,
        source,
        note,
        exact_weight_bytes,
        active_params,
        supported_ks,
        acceptance_alpha_by_k,
        exact_weight_bytes_by_precision,
    )


def _eagle3_profile(
    draft_params: float, alpha: float, default_k: int, source: str, note: str
) -> SpeculativeProfile:
    return SpeculativeProfile(
        "EAGLE-3 speculator",
        "eagle3",
        draft_params,
        1,
        False,
        default_k,
        alpha,
        0.05,
        source,
        note,
        draft_params * 2.0,
        draft_params,
    )


def _dflash_profile(
    draft_params: float,
    alpha: float,
    default_k: int,
    source: str,
    note: str,
    draft_layers: int = 5,
    exact_weight_bytes: float = 0.0,
    supported_ks: tuple[int, ...] = (),
    acceptance_alpha_by_k: tuple[tuple[int, float], ...] = (),
) -> SpeculativeProfile:
    return SpeculativeProfile(
        "DFlash block-diffusion speculator",
        "dflash",
        draft_params,
        draft_layers,
        True,
        default_k,
        alpha,
        0.08,
        source,
        note,
        exact_weight_bytes or draft_params * 2.0,
        draft_params,
        supported_ks,
        acceptance_alpha_by_k,
    )


def _dspark_profile(
    draft_params: float,
    alpha: float,
    source: str,
    note: str,
    *,
    exact_weight_bytes: float = 0.0,
    draft_layers: int = 5,
    kv_overhead: float = 0.0,
    default_k: int = 7,
) -> SpeculativeProfile:
    """Published fixed-depth parallel DSpark profile.

    DSpark attached checkpoints execute their draft layers in one block pass.
    ``kv_overhead`` remains explicit because hybrid/recurrent draft state is not
    equivalent to an ordinary full-attention KV cache.
    """
    return SpeculativeProfile(
        "DSpark parallel speculator",
        "dspark",
        draft_params,
        draft_layers,
        True,
        default_k,
        alpha,
        kv_overhead,
        source,
        note,
        exact_weight_bytes,
        draft_params,
        (default_k,),
        ((default_k, alpha),),
    )


NGRAM_SPECULATIVE_PROFILE = SpeculativeProfile(
    "N-gram (training-free)",
    "ngram",
    0.0,
    0,
    False,
    5,
    0.35,
    0.0,
    "https://specdecode-bench.github.io/",
    "Zero extra memory. Acceptance is workload-dependent: wins on high prompt-output overlap "
    "(code editing, BLEU-4 > 0.6, up to ~2.75x), modest elsewhere. Conservative alpha.",
)

# Capability flags. Projects can require one or more; models must supply them to be eligible.
# Kept deliberately coarse — the planner isn't a model quality benchmark, it's a capacity model.
MODEL_CAPABILITIES: tuple[str, ...] = ("tools", "ctx_128k", "images", "audio", "reasoning")
CAPABILITY_LABELS = {
    "tools": "Tool use",
    "ctx_128k": "≥128k ctx",
    "images": "Image input",
    "audio": "Audio input",
    "reasoning": "Thinking / reasoning",
}
# Tool use remains the common default. Long-context eligibility is derived from the
# model's explicit context limit below instead of being granted to every text model.
DEFAULT_MODEL_CAPABILITIES: frozenset[str] = frozenset({"tools"})


@dataclass(frozen=True)
class SharedSparseAttention:
    """CED/CSA2 runtime layout; cache formats are independent of weight precision."""

    encoder_layers: int
    kv_source_layers: tuple[int, ...]
    index_source_layers: tuple[int, ...]
    candidate_source_layer: int
    candidate_tokens: int
    main_bytes_per_row: float
    index_bytes_per_row: float
    local_bytes_per_row: float


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    cat: str
    color: str
    total_params: float  # parameter count
    active_params: float  # activated parameter count
    is_moe: bool
    layers: int
    num_heads: int
    kv_heads: int
    head_dim: int
    is_mla: bool
    mla_kv_dim: int = 0
    mla_rope_dim: int = 0
    mla_tp_supported: bool = False
    kv_layers: int = -1
    # Unique local cache producers when later layers reuse earlier K/V. Reads
    # and attention FLOPs still follow the complete attention stack.
    local_kv_layers: int = -1
    # Effective parameter passes for recurrent-depth inference. Attention/cache
    # layer counts independently describe the executed/cached logical layers.
    parameter_passes: float = 1.0
    bf16_weight_bytes_per_param: float = 2.0
    fp8_weight_bytes_per_param: float = 1.0
    hidden: bool = False
    extra_capabilities: frozenset[str] = frozenset()
    # Benchmark-anchored capability axes used by the revenue projection.
    # quality ∈ [0,1]: abstract success axis paired with task difficulty via success_rate().
    # token_efficiency > 0: per-model token-budget multiplier baseline — 1.0 = 10M output
    # tokens on Artificial Analysis' Intelligence Index, >1 = uses fewer tokens, <1 = verbose.
    quality: float = 0.5
    quality_confidence: float = 1.0
    token_efficiency: float = 1.0
    hidden_dim: int = 0
    attention_layers: int = -1
    local_attention_layers: int = 0
    local_attention_window: int = 0
    local_attention_heads: int = 0
    local_attention_head_dim: int = 0
    local_kv_heads: int = 0
    local_kv_head_dim: int = 0
    # Explicit value width for unequal K/V projections; zero keeps equal widths.
    kv_value_head_dim: int = 0
    global_kv_heads: int = 0
    global_head_dim: int = 0
    shared_key_value: bool = False
    linear_attention_layers: int = 0
    linear_attention_heads: int = 0
    linear_attention_head_dim: int = 0
    linear_attention_k_heads: int = 0
    linear_attention_k_head_dim: int = 0
    linear_attention_conv_kernel: int = 0
    # Per-sequence elements in standalone gated short-convolution caches. These
    # have no recurrent matrix; storage follows convolution precision, not weights.
    short_conv_state_elements: int = 0
    attention_query_heads: int = 0
    # Some MLA checkpoints expose a wider Q/K head than the value head. The
    # legacy ``head_dim`` remains the Q/K width; zero preserves equal QK/V.
    attention_value_head_dim: int = 0
    # Sparse attention keeps a bounded set of selected KV positions but still
    # runs a lightweight indexer over the available context. Index-sharing
    # architectures can evaluate that indexer in fewer layers than the main
    # attention stack and reuse the selected positions in the remaining layers.
    sparse_attention_top_k: int = 0
    sparse_indexer_heads: int = 0
    sparse_indexer_head_dim: int = 0
    sparse_indexer_layers: int = 0
    # IndexPool-style architectures pool source keys for the indexer without
    # compressing the main attention KV. The compact key width is expressed in
    # elements so its storage follows the selected KV-cache precision.
    sparse_indexer_compression_ratio: int = 0
    sparse_indexer_cache_elements_per_compressed_token: int = 0
    # Per-target-layer compressed-attention ratios. A zero ratio denotes a
    # sliding-window-only layer; positive ratios retain one compressed KV row
    # per ``ratio`` source tokens in addition to the live window. Architectures
    # such as DeepSeek V4 mix several ratios, so a single global top-k cannot
    # represent either their KV residency or their decode read traffic.
    attention_compression_ratios: tuple[int, ...] = ()
    compressed_attention_window: int = 0
    compressed_attention_indexer_ratio: int = 0
    # Runtime-format bytes read for one compressed indexer key. This is kept
    # separate from indexer FLOP geometry because serving kernels can store a
    # compact FP8/FP4 key rather than ``heads * head_dim`` elements.
    sparse_indexer_cache_bytes_per_token: float = 0.0
    attention_label: str = ""
    # Optional architecture metadata for models whose depth mixing and sparse
    # channel mixing cannot be inferred from the ordinary transformer fields.
    attention_residual_block_size: int = 0
    moe_latent_dim: int = 0
    moe_intermediate_dim: int = 0
    moe_routed_experts: int = 0
    moe_active_experts: int = 0
    moe_shared_experts: int = 0
    activation_label: str = ""
    capabilities_override: frozenset[str] | None = None
    realtime_profile: RealtimeProfile | None = None
    embedding_profile: EmbeddingProfile | None = None
    # Maximum combined prompt + generated tokens accepted by the model. 131072 is
    # the catalog default for current text models; legacy/short-context families
    # override it at their definitions. Embedding models retain their profile cap.
    max_context_tokens: int = 131072
    speculative_profiles: tuple[SpeculativeProfile, ...] = ()
    # The released checkpoint format shown first in the precision menu.  The
    # stored assignment remains the real calculation precision (bf16/fp8/fp4),
    # so existing scenarios and every roofline formula remain compatible.
    native_precision: str = "bf16"
    native_precision_label: str = ""
    native_precision_note: str = ""
    prefill_active_params: float = 0.0
    conditional_memory_params: float = 0.0
    conditional_memory_weight_bytes: float = 0.0
    conditional_memory_lookup_bytes_per_token: float = 0.0
    conditional_memory_layers: tuple[int, ...] = ()
    # Offloaded tables keep their stored precision independently of backbone weights.
    conditional_memory_on_host: bool = False
    shared_sparse_attention: SharedSparseAttention | None = None
    architecture_note: str = ""
    selected_artifact_id: str = ""
    execution_backend: str = "legacy"
    cache_precision: str = "legacy"
    recurrent_precision: str = "legacy"
    serving_runtime: str = "generic"
    runtime_version: str = ""
    # Reference loaders can cast native files to another resident dtype while
    # using BF16 compute. Preserve file storage separately from runtime VRAM.
    native_runtime_weight_bytes: float = 0.0
    # Explicit text-path traffic for dense multimodal models and table-heavy
    # backbones; zero preserves historical full-checkpoint read assumptions.
    active_weight_params: float = 0.0

    @property
    def cache_key(self) -> str:
        return "|".join(
            (
                self.key,
                self.selected_artifact_id,
                self.execution_backend,
                self.cache_precision,
                self.recurrent_precision,
                self.serving_runtime,
                self.runtime_version,
            )
        )

    @property
    def capabilities(self) -> frozenset[str]:
        base = (
            self.capabilities_override
            if self.capabilities_override is not None
            else DEFAULT_MODEL_CAPABILITIES
        )
        capabilities = (base | self.extra_capabilities) - {"ctx_128k"}
        if (
            not self.is_asr_model
            and not self.is_embedding_model
            and not self.is_decision_model
            and self.max_context_tokens >= 131072
        ):
            capabilities = capabilities | {"ctx_128k"}
        return capabilities

    @property
    def is_realtime_only(self) -> bool:
        """Backward-compatible alias for older ASR classification call sites."""
        return self.is_asr_model

    @property
    def is_asr_model(self) -> bool:
        return self.realtime_profile is not None

    @property
    def is_streaming_asr(self) -> bool:
        return self.realtime_profile is not None and self.realtime_profile.streaming

    @property
    def asr_mode_label(self) -> str:
        return "Realtime" if self.is_streaming_asr else "Non-realtime"

    @property
    def decision_profile(self) -> DecisionProfile | None:
        return DECISION_PROFILES.get(self.key)

    @property
    def is_decision_model(self) -> bool:
        return self.decision_profile is not None

    @property
    def is_embedding_model(self) -> bool:
        return self.embedding_profile is not None

    @property
    def available_spec_profiles(self) -> tuple[SpeculativeProfile, ...]:
        # N-gram needs no drafter and is always available to plain text models.
        if self.is_asr_model or self.is_embedding_model or self.is_decision_model:
            return ()
        return self.speculative_profiles + (NGRAM_SPECULATIVE_PROFILE,)

    @property
    def size_label(self) -> str:
        def fmt_b(params: float) -> str:
            b = params / 1e9
            if b >= 1000:
                return f"{b / 1000:.1f}T"
            if b < 1:
                return f"{b:.2f}".rstrip("0").rstrip(".")
            if b < 10:
                return f"{b:.1f}".rstrip("0").rstrip(".")
            return f"{b:.0f}"

        tp_b = fmt_b(self.total_params)
        ap_b = fmt_b(self.active_params)
        if self.is_moe:
            return f"{tp_b}B-A{ap_b}B"
        return f"{tp_b}B"

    @property
    def hidden_size(self) -> int:
        return self.hidden_dim or self.num_heads * self.head_dim

    @property
    def attention_layer_count(self) -> int:
        return self.layers if self.attention_layers < 0 else self.attention_layers

    @property
    def kv_layer_count(self) -> int:
        return self.attention_layer_count if self.kv_layers < 0 else self.kv_layers

    @property
    def local_attention_head_count(self) -> int:
        return self.local_attention_heads or self.attention_query_head_count

    @property
    def local_attention_head_size(self) -> int:
        return self.local_attention_head_dim or self.head_dim

    @property
    def local_kv_head_count(self) -> int:
        return self.local_kv_heads or self.kv_heads

    @property
    def local_kv_head_size(self) -> int:
        return self.local_kv_head_dim or self.local_attention_head_size

    @property
    def attention_query_head_count(self) -> int:
        return self.attention_query_heads or self.num_heads

    @property
    def attention_value_head_size(self) -> int:
        return self.attention_value_head_dim or self.head_dim

    @property
    def linear_attention_layer_count(self) -> int:
        return max(self.linear_attention_layers, 0)

    @property
    def linear_attention_head_count(self) -> int:
        return self.linear_attention_heads or self.num_heads

    @property
    def linear_attention_head_size(self) -> int:
        return self.linear_attention_head_dim or self.head_dim

    @property
    def linear_attention_k_head_count(self) -> int:
        return self.linear_attention_k_heads or self.linear_attention_head_count

    @property
    def linear_attention_k_head_size(self) -> int:
        return self.linear_attention_k_head_dim or self.linear_attention_head_size

    @property
    def linear_attention_kernel_size(self) -> int:
        return max(self.linear_attention_conv_kernel, 1)

    @property
    def attention_residual_block_count(self) -> int:
        block_size = max(int(self.attention_residual_block_size), 0)
        if block_size <= 0:
            return 0
        return math.ceil(max(int(self.layers), 0) / block_size)

    @property
    def attention_residual_source_count(self) -> int:
        # Block AttnRes also keeps the embedding representation as a source.
        blocks = self.attention_residual_block_count
        return blocks + 1 if blocks else 0

    def weight_bytes_per_param(self, prec: str) -> float:
        prec = normalize_precision(prec)
        profile = self.quantization_profile(prec)
        if profile is not None:
            return profile.weight_bytes_per_param(self.total_params)
        if self.conditional_memory_params > 0:
            backbone = self.total_params - self.conditional_memory_params
            return (
                backbone * PRECISION_SPECS[prec].effective_weight_bytes_per_param
                + self.conditional_memory_weight_bytes
            ) / self.total_params
        if prec == "bf16":
            return self.bf16_weight_bytes_per_param
        if prec == "fp8":
            return self.fp8_weight_bytes_per_param
        # Keep model-specific high-precision islands when a native FP8 catalog entry is
        # already above 1 B/param. This avoids pretending FP4 converts every tensor.
        retained_bpp = max(
            0.0,
            self.fp8_weight_bytes_per_param
            - PRECISION_SPECS["fp8"].effective_weight_bytes_per_param,
        )
        return PRECISION_SPECS[prec].effective_weight_bytes_per_param + retained_bpp

    def uses_mixed_weight_precision(self, prec: str) -> bool:
        if self.quantization_profile(prec) is not None:
            return True
        return not math.isclose(
            self.weight_bytes_per_param(prec), bytes_per_param(prec), rel_tol=1e-9, abs_tol=1e-9
        )

    def weight_bytes(self, prec: str) -> float:
        """Complete checkpoint storage, including any host-resident tables."""
        profile = self.quantization_profile(prec)
        if profile is not None:
            return profile.total_weight_bytes
        return self.total_params * self.weight_bytes_per_param(prec)

    @property
    def system_ram_weight_bytes(self) -> float:
        """Host table storage per model copy, excluding runtime/loader overhead."""
        return self.conditional_memory_weight_bytes if self.conditional_memory_on_host else 0.0

    def host_weight_bytes(self, prec: str) -> float:
        """Precision-specific host table storage per model copy (e.g. FP8 vs BF16 N-gram table)."""
        if not self.conditional_memory_on_host:
            return 0.0
        profile = self.quantization_profile(prec)
        if profile is not None and profile.host_weight_bytes_override is not None:
            return profile.host_weight_bytes_override
        return self.system_ram_weight_bytes

    def gpu_weight_bytes(self, prec: str) -> float:
        """Resident GPU weights, excluding separately provisioned host tables."""
        resident = self.weight_bytes(prec) - self.host_weight_bytes(prec)
        if (
            normalize_precision(prec) == self.native_precision_key
            and self.native_runtime_weight_bytes
        ):
            resident = self.native_runtime_weight_bytes
        if self.execution_backend == "expanded":
            resident = max(
                resident,
                (
                    self.total_params
                    - (self.conditional_memory_params if self.conditional_memory_on_host else 0)
                )
                * 2.0,
            )
        return resident

    def weight_memory(self, prec: str) -> WeightMemory:
        checkpoint = self.weight_bytes(prec)
        gpu = self.gpu_weight_bytes(prec)
        host = self.host_weight_bytes(prec)
        repacking = max(0.0, gpu + host - checkpoint)
        return WeightMemory(
            checkpoint,
            gpu,
            host,
            repacking,
            max(checkpoint, gpu + host),
        )

    def compute_shares(self, prec: str, phase: str = "decode") -> dict[str, float]:
        profile = self.quantization_profile(prec)
        if (
            self.execution_backend != "legacy"
            and phase == "prefill"
            and self.prefill_active_params
            and self.prefill_active_params != self.active_params
        ):
            return {"bf16": 1.0}  # no phase-specific operator inventory; conservative bound
        return profile.compute_precision_shares if profile else {normalize_precision(prec): 1.0}

    def weight_components(self, prec: str, phase: str = "decode") -> tuple[WeightComponent, ...]:
        profile = self.quantization_profile(prec)
        params = (
            (self.prefill_active_params or self.active_params)
            if phase == "prefill"
            else self.active_params
        )
        if not self.is_moe:
            params = self.active_weight_params or (
                self.total_params - self.conditional_memory_params
            )
        shares = self.compute_shares(prec, phase)
        return tuple(
            WeightComponent(
                "routed experts / quantized linears"
                if fmt in {"mxfp4", "nvfp4"}
                else "retained attention / shared experts / other linears"
                if fmt == "bf16"
                else "FP8 projections / shared operators",
                fmt,
                "BF16" if self.execution_backend in {"w4a16", "expanded"} else "runtime-dependent",
                params * share,
                PRECISION_SPECS[fmt].effective_weight_bytes_per_param,
                profile.active_traffic_evidence if profile else "generic conversion estimate",
            )
            for fmt, share in shares.items()
            if share > 0
        )

    def weight_gb(self, prec: str) -> float:
        return self.weight_bytes(prec) / 1e9

    def active_weight_bytes(self, prec: str, phase: str = "decode") -> float:
        profile = self.quantization_profile(prec)
        if self.active_weight_params > 0:
            if self.execution_backend == "expanded":
                return self.active_weight_params * 2.0
            bpp = (
                profile.active_weight_bytes_per_param(self.total_params)
                if profile is not None
                else PRECISION_SPECS[normalize_precision(prec)].effective_weight_bytes_per_param
                if self.conditional_memory_params > 0
                else self.weight_bytes_per_param(prec)
            )
            return self.active_weight_params * bpp
        if self.execution_backend != "legacy":
            if self.execution_backend == "expanded":
                params = (
                    (self.prefill_active_params or self.active_params)
                    if phase == "prefill"
                    else self.active_params
                )
                return params * 2.0
            if (
                profile
                and profile.active_weight_bytes_per_param_override is not None
                and not (
                    phase == "prefill"
                    and self.prefill_active_params
                    and self.prefill_active_params != self.active_params
                )
            ):
                params = (
                    (self.prefill_active_params or self.active_params)
                    if phase == "prefill"
                    else self.active_params
                )
                return params * profile.active_weight_bytes_per_param_override
            if self.is_moe:
                return sum(c.active_bytes for c in self.weight_components(prec, phase))
        if profile is not None:
            params = self.active_params if self.is_moe else self.total_params
            return params * profile.active_weight_bytes_per_param(self.total_params)
        params = self.active_params if self.is_moe else self.total_params
        if self.conditional_memory_params > 0:
            return (
                params * PRECISION_SPECS[normalize_precision(prec)].effective_weight_bytes_per_param
            )
        return params * self.weight_bytes_per_param(prec)

    def kv_cache_bytes_per_elem(self, prec: str) -> float:
        if self.cache_precision in {"bf16", "fp8"}:
            return 2.0 if self.cache_precision == "bf16" else 1.0
        profile = self.quantization_profile(prec)
        if profile is not None:
            return profile.kv_cache_bytes_per_elem
        return kv_cache_bytes_per_elem(prec)

    def recurrent_bytes_per_elem(self, prec: str) -> float:
        if self.recurrent_precision == "legacy":
            return self.kv_cache_bytes_per_elem(prec)
        return 2.0 if self.recurrent_precision == "bf16" else 4.0

    def convolution_bytes_per_elem(self, prec: str) -> float:
        return self.kv_cache_bytes_per_elem(prec) if self.recurrent_precision == "legacy" else 2.0

    def quantization_profile(self, prec: str) -> QuantizationProfile | None:
        if self.selected_artifact_id:
            selected = MODEL_ARTIFACT_PROFILES.get((self.key, self.selected_artifact_id))
            if selected is not None and selected.precision_key == normalize_precision(prec):
                return selected
            if self.selected_artifact_id == f"estimate:{normalize_precision(prec)}":
                return None
        return get_quantization_profile(self.key, prec)

    def weight_precision_display(self, prec: str, fallback: str = "") -> str:
        """Keep integer checkpoint formats distinct from their legacy float slot."""
        profile = self.quantization_profile(prec)
        if profile and "INT" in profile.format_scheme.encoding:
            return profile.format_scheme.encoding
        return fallback or PRECISION_SPECS[normalize_precision(prec)].label

    @property
    def native_precision_key(self) -> str:
        return normalize_precision(self.native_precision)

    @property
    def native_precision_display(self) -> str:
        return self.native_precision_label or PRECISION_SPECS[self.native_precision_key].label

    @property
    def native_precision_description(self) -> str:
        if self.native_precision_note:
            return self.native_precision_note
        return PRECISION_SPECS[self.native_precision_key].description


QUANTIZATION_CAPTURED_AT = "2026-05-22"


def _nvfp4_profile(
    *,
    model_key: str,
    source_repo: str,
    source_revision: str,
    source_downloads: int,
    source_kind: str = "exact",
    storage_format_counts: dict[str, int] | None = None,
    compute_precision_shares: dict[str, float] | None = None,
    quantized: tuple[str, ...] = (),
    retained: tuple[str, ...] = (),
    total_weight_bytes_override: float | None = None,
    notes: str = "",
    captured_at: str = QUANTIZATION_CAPTURED_AT,
) -> tuple[tuple[str, str], QuantizationProfile]:
    return (
        (model_key, "nvfp4"),
        QuantizationProfile(
            precision_key="nvfp4",
            label="NVFP4",
            source_repo=source_repo,
            source_revision=source_revision,
            source_downloads=source_downloads,
            captured_at=captured_at,
            source_kind=source_kind,
            quant_algo="NVFP4",
            kv_cache_format="FP8",
            kv_cache_bytes_per_elem=1.0,
            group_size=16,
            storage_format_counts=storage_format_counts or {},
            compute_precision_shares=compute_precision_shares or {"nvfp4": 1.0},
            quantized=quantized,
            retained=retained,
            total_weight_bytes_override=total_weight_bytes_override,
            notes=notes,
        ),
    )


def _artifact_profile(
    *,
    model_key: str,
    precision_key: str,
    label: str,
    source_repo: str,
    source_revision: str,
    total_weight_bytes: float,
    compute_precision_shares: dict[str, float],
    quantized: tuple[str, ...],
    retained: tuple[str, ...],
    notes: str,
    quant_algo: str,
    kv_cache_format: str = "FP8",
    group_size: int | None = None,
    storage_format_counts: dict[str, int] | None = None,
    captured_at: str = "2026-09-02",
    container: str = "safetensors",
    scheme: QuantizationScheme | None = None,
    storage_evidence: str = "exact tensor bytes",
) -> tuple[tuple[str, str], QuantizationProfile]:
    return (
        (model_key, precision_key),
        QuantizationProfile(
            precision_key=precision_key,
            label=label,
            source_repo=source_repo,
            source_revision=source_revision,
            source_downloads=0,
            captured_at=captured_at,
            source_kind="exact",
            quant_algo=quant_algo,
            kv_cache_format=kv_cache_format,
            kv_cache_bytes_per_elem=2.0 if kv_cache_format == "BF16" else 1.0,
            group_size=group_size,
            storage_format_counts=storage_format_counts or {},
            compute_precision_shares=compute_precision_shares,
            quantized=quantized,
            retained=retained,
            total_weight_bytes_override=total_weight_bytes,
            notes=notes,
            container=container,
            scheme=scheme,
            storage_evidence=storage_evidence,
        ),
    )


MODEL_QUANTIZATION_PROFILES: dict[tuple[str, str], QuantizationProfile] = dict(
    [
        _artifact_profile(
            model_key="qwen38-27b",
            precision_key="fp8",
            label="Official FP8",
            source_repo="Qwen/Qwen3.8-27B-FP8",
            source_revision="017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
            total_weight_bytes=30_863_648_224,
            storage_format_counts={"BF16": 3_082_220_272, "F8_E4M3": 24_699_207_680},
            compute_precision_shares={"fp8": 0.889, "bf16": 0.111},
            quantized=("language linear weights FP8",),
            retained=("vision, embeddings, norms, and excluded tensors BF16",),
            quant_algo="official block FP8",
            notes="Exact official FP8 shard inventory; 30.864 GB of indexed tensor data.",
        ),
        _artifact_profile(
            model_key="qwen38-27b",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/Qwen3.8-27B-NVFP4",
            source_revision="dbb8f445b3145f8a4c18ddc769f032d57d32867c",
            total_weight_bytes=21_921_428_072,
            compute_precision_shares={"nvfp4": 0.78, "fp8": 0.08, "bf16": 0.14},
            quantized=("language linear weights NVFP4", "supported projections FP8"),
            retained=("vision, embeddings, norms, and excluded tensors BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact indexed artifact footprint; compute-format shares are conservative tensor-role proxies pending full header classification.",
            captured_at="2026-09-16",
        ),
        _artifact_profile(
            model_key="qwen38-2.4t-a95b",
            precision_key="fp8",
            label="Official FP8",
            source_repo="Qwen/Qwen3.8-2.4T-A95B-FP8",
            source_revision="d2dc35658bcf77e66643428cb52e774cc3b5bd29",
            total_weight_bytes=2_495_773_699_840,
            storage_format_counts={"BF16": 49_590_974_336, "F8_E4M3": 2_396_591_751_168},
            compute_precision_shares={"fp8": 0.98, "bf16": 0.02},
            quantized=("transformer linear weights FP8",),
            retained=("embeddings, norms, routers, and excluded tensors BF16",),
            quant_algo="official block FP8",
            notes="Exact official FP8 shard inventory; 2.496 TB of indexed tensor data.",
        ),
        _artifact_profile(
            model_key="qwen38-2.4t-a95b",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/Qwen3.8-2.4T-A95B-NVFP4",
            source_revision="049fa3b549c6d0cbca8355dc7e5d73585e41d2d0",
            total_weight_bytes=1_444_420_107_432,
            storage_format_counts={
                "BF16": 35_470_849_920,
                "U8": 1_185_410_973_696,
                "F8_E4M3": 39_889_928_192,
            },
            compute_precision_shares={"nvfp4": 0.88, "fp8": 0.10, "bf16": 0.02},
            quantized=("MoE experts NVFP4", "attention and GDN projections FP8"),
            retained=("embeddings, norms, routers, and MTP tensors BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact 200-shard artifact footprint; optional NVFP4 KV is not selected by this FP8-KV profile.",
        ),
        _artifact_profile(
            model_key="qwen38-flash-next",
            precision_key="fp8",
            label="Official FP8",
            source_repo="Qwen/Qwen3.8-Flash-Next-FP8",
            source_revision="236dfdf285828023ca3bcd3f37366c58a3469b13",
            total_weight_bytes=185_487_179_488,
            storage_format_counts={"BF16": 5_487_198_064, "F8_E4M3": 174_512_783_360},
            compute_precision_shares={"fp8": 0.97, "bf16": 0.03},
            quantized=("main, N-gram embedding, and supported linear tensors FP8",),
            retained=("excluded tensors BF16",),
            quant_algo="official block FP8",
            notes="Exact official FP8 inventory, including the 51B N-gram table and bundled MTP tensors.",
        ),
        _artifact_profile(
            model_key="qwen38-flash-next",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/Qwen3.8-Flash-Next-NVFP4",
            source_revision="fc694b54fb0174e0913e6adf86691ef85a4ead47",
            total_weight_bytes=132_639_846_394,
            compute_precision_shares={"nvfp4": 0.68, "fp8": 0.12, "bf16": 0.20},
            quantized=(
                "main routed experts NVFP4",
                "MTP routed experts and PLE N-gram tensors FP8",
            ),
            retained=("attention, shared experts, embeddings, norms, and excluded tensors BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact indexed artifact footprint including conditional N-gram and MTP storage; compute-format shares follow the published tensor-role policy and are not benchmark-derived.",
            captured_at="2026-09-16",
        ),
        _artifact_profile(
            model_key="muse-glimmer-30b",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/Muse-Glimmer-30B-NVFP4",
            source_revision="47818374517751c48c55cde2621594926b1888b6",
            total_weight_bytes=24_669_346_036,
            compute_precision_shares={"nvfp4": 0.72, "fp8": 0.08, "bf16": 0.20},
            quantized=(
                "language MLP and supported linear weights NVFP4",
                "selected projections FP8",
            ),
            retained=("vision encoder, attention-sensitive tensors, embeddings, and norms BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact indexed artifact footprint; the mixed compute shares conservatively retain the multimodal and attention-sensitive islands.",
            captured_at="2026-09-16",
        ),
        (
            ("deepseek-v4.1-flash", "mxfp4"),
            QuantizationProfile(
                precision_key="mxfp4",
                label="Native MXFP4/FP8",
                source_repo="deepseek-ai/DeepSeek-V4.1-Flash-1017",
                source_revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
                source_downloads=0,
                captured_at="2026-09-10",
                source_kind="exact",
                quant_algo="native mixed MXFP4/FP8",
                kv_cache_format="FP4 global + FP8 SWA (fixed runtime layout)",
                kv_cache_bytes_per_elem=1.0,
                group_size=32,
                storage_format_counts={},
                # 40 * 6 * 3 * 5120 * 2304 = 8.493B active routed weights.
                # Remaining active operators conservatively charged as BF16.
                compute_precision_shares={"mxfp4": 0.5308416, "bf16": 0.4691584},
                quantized=("routed experts MXFP4", "dense projections and Engram FP8"),
                retained=("BF16 exclusions; bundled DSpark and vision tensors",),
                total_weight_bytes_override=510_286_023_000,
                active_weight_bytes_per_param_override=0.5308416 * 0.53125 + 0.4691584 * 2,
                notes="Exact indexed storage including Engram, vision and DSpark. Compute shares and active traffic are conservative geometry-derived proxies, not benchmarks; non-routed active work is charged at BF16. Engram tables occupy system RAM; their 202.758 GB is subtracted only for GPU residency, preserving full checkpoint storage. DSpark speedup is uncalibrated and disabled.",
            ),
        ),
        _artifact_profile(
            model_key="deepseek-v4-pro",
            precision_key="mxfp4",
            label="Native MXFP4/FP8",
            source_repo="deepseek-ai/DeepSeek-V4-Pro-0813",
            source_revision="72e1d3230f6c080a530b0a1d46f8eb4602340597",
            total_weight_bytes=892_727_580_904,
            compute_precision_shares={"mxfp4": 0.85, "fp8": 0.14, "bf16": 0.01},
            quantized=("routed experts MXFP4", "attention and shared-expert projections FP8"),
            retained=("norms, embeddings, and excluded tensors BF16",),
            quant_algo="native mixed MXFP4/FP8",
            group_size=32,
            notes="Exact 0813 indexed checkpoint footprint; bundled DSpark tensors remain part of resident storage.",
        ),
        _artifact_profile(
            model_key="deepseek-v4-flash",
            precision_key="mxfp4",
            label="Native MXFP4/FP8",
            source_repo="deepseek-ai/DeepSeek-V4-Flash-0731",
            source_revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062",
            total_weight_bytes=166_878_536_440,
            compute_precision_shares={"mxfp4": 0.84, "fp8": 0.15, "bf16": 0.01},
            quantized=("routed experts MXFP4", "supported dense projections FP8"),
            retained=(
                "attention, norms, embeddings, and DSpark exclusions at published higher precision",
            ),
            quant_algo="native mixed MXFP4/FP8",
            group_size=32,
            notes="Exact 0731 indexed checkpoint footprint.",
        ),
        _artifact_profile(
            model_key="deepseek-v4-pro",
            precision_key="nvfp4",
            label="NVIDIA NVFP4 compatibility",
            source_repo="nvidia/DeepSeek-V4-Pro-0813-NVFP4",
            source_revision="a6ed51e09c9f9ae455c424cc7b83a322d6744485",
            total_weight_bytes=892_727_580_904,
            compute_precision_shares={"nvfp4": 0.85, "fp8": 0.14, "bf16": 0.01},
            quantized=("routed MoE operators NVFP4",),
            retained=("attention, shared experts, head, and DSpark unquantized",),
            quant_algo="NVIDIA MXFP4-to-NVFP4 compatibility cast",
            group_size=16,
            notes="Indexed metadata matches the source footprint; NVIDIA notes the served artifact is slightly larger, so this is a compatibility/performance option rather than a smaller quant.",
        ),
        _artifact_profile(
            model_key="deepseek-v4-flash",
            precision_key="nvfp4",
            label="NVIDIA NVFP4 compatibility",
            source_repo="nvidia/DeepSeek-V4-Flash-0731-NVFP4",
            source_revision="f1caa71142bd0be02f728c79f75042ac1e461579",
            total_weight_bytes=166_878_536_440,
            compute_precision_shares={"nvfp4": 0.84, "fp8": 0.15, "bf16": 0.01},
            quantized=("routed experts losslessly cast from MXFP4 to NVFP4",),
            retained=("DSpark and unsupported tensors at source precision",),
            quant_algo="NVIDIA MXFP4-to-NVFP4 compatibility cast",
            group_size=16,
            notes="Compatibility/performance artifact; the source checkpoint was already four-bit for routed experts, so this is not modeled as a smaller footprint.",
        ),
        _artifact_profile(
            model_key="kimi-k3",
            precision_key="nvfp4",
            label="NVIDIA NVFP4 compatibility",
            source_repo="nvidia/Kimi-K3-NVFP4",
            source_revision="b2428a0b83a8b712ff2e1a8448a103d4175341f1",
            total_weight_bytes=1_609_777_087_808,
            compute_precision_shares={"nvfp4": 0.47, "fp8": 0.18, "bf16": 0.35},
            quantized=("routed experts NVFP4", "supported KDA/MLA projections block FP8"),
            retained=(
                "latent/shared experts, routers, towers, and unsupported tensors higher precision",
            ),
            quant_algo="NVIDIA mixed NVFP4/FP8 compatibility",
            group_size=16,
            notes="Validated at 196,608 tokens on 8×B300. This Blackwell alternative is larger than Kimi's native MXFP4 artifact and is not listed as a smaller quant.",
        ),
        _artifact_profile(
            model_key="nemotron35-lightning",
            precision_key="nvfp4",
            label="NVIDIA NVFP4 QAD",
            source_repo="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
            source_revision="cc84af2fe71647d87f4486c064f320e1e7535243",
            total_weight_bytes=21_559_589_596,
            compute_precision_shares={"nvfp4": 0.74, "fp8": 0.12, "bf16": 0.14},
            quantized=("MoE/shared/head and Mamba linears NVFP4/FP8",),
            retained=(
                "attention projections, embeddings, routers, norms, convolutions, and MTP BF16",
            ),
            quant_algo="NVIDIA QAD four_over_six NVFP4",
            group_size=16,
            notes="Exact 52-shard QAD artifact; NVIDIA reports 98.97% median score recovery versus BF16.",
        ),
        _artifact_profile(
            model_key="glm53f",
            precision_key="fp8",
            label="Native block FP8",
            source_repo="zai-org/GLM-5.3-Flash",
            source_revision="c54b8d14c81437589ce7db2bece34f157bd90203",
            total_weight_bytes=320_833_372_408,
            compute_precision_shares={"fp8": 0.96, "bf16": 0.04},
            quantized=("most language weights block FP8",),
            retained=("6.93B BF16 parameters and small FP32 islands",),
            quant_algo="native block FP8",
            notes="Exact base-model safetensors inventory; the optional next-token module is charged separately when native MTP is enabled.",
        ),
        _artifact_profile(
            model_key="glm53f",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/GLM-5.3-Flash-NVFP4",
            source_revision="09b04e5e74bca08ca8549fc736d4cdd8624bfde3",
            total_weight_bytes=204_419_110_596,
            compute_precision_shares={"nvfp4": 0.78, "fp8": 0.10, "bf16": 0.12},
            quantized=(
                "MoE and supported language linear weights NVFP4",
                "selected projections FP8",
            ),
            retained=("attention, embeddings, routers, norms, and excluded tensors BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact indexed artifact footprint; compute-format shares are conservative tensor-role proxies pending full header classification.",
            captured_at="2026-09-16",
        ),
        _nvfp4_profile(
            model_key="g31",
            source_repo="nvidia/Gemma-4-31B-IT-NVFP4",
            source_revision="e5ef03afa233c35cb000323ff098d4291e1dd07c",
            source_downloads=2_281_570,
            storage_format_counts={
                "BF16": 10_464_098_156,
                "U8": 10_404_495_360,
                "F8_E4M3": 1_300_561_920,
                "F32": 360,
            },
            compute_precision_shares={"nvfp4": 0.62, "bf16": 0.38},
            quantized=("language MLP weights: packed FP4 payload + FP8 scales",),
            retained=(
                "language self-attention BF16",
                "embeddings BF16",
                "vision tower BF16",
                "lm_head BF16",
            ),
            notes="HF quant config excludes every language self-attention block, the vision tower, embed_vision, and lm_head.",
        ),
        _nvfp4_profile(
            model_key="g26",
            source_repo="nvidia/Gemma-4-26B-A4B-NVFP4",
            source_revision="a19cfe00be84568a6867111c9a68c9c44fdcffe6",
            source_downloads=923_412,
            storage_format_counts={
                "BF16": 2_967_950_926,
                "U8": 11_418_992_640,
                "F8_E4M3": 1_427_374_080,
            },
            compute_precision_shares={"nvfp4": 0.72, "bf16": 0.28},
            quantized=("later language MoE/MLP tensors: packed FP4 payload + FP8 scales",),
            retained=(
                "early language layers BF16",
                "routers BF16",
                "vision tower BF16",
                "lm_head BF16",
            ),
            notes="HF quant config excludes language layers 0-29 plus routers/self-attention, vision tower, embed_vision, and lm_head.",
        ),
        _nvfp4_profile(
            model_key="q35",
            source_repo="txn545/Qwen3.5-35B-A3B-NVFP4",
            source_revision="63ffbd1d5ca18043b67ea5302238afe3929fddb2",
            source_downloads=26_399,
            storage_format_counts={
                "F32": 61_700,
                "BF16": 3_613_738_864,
                "F8_E4M3": 2_021_130_240,
                "U8": 16_169_041_920,
            },
            compute_precision_shares={"nvfp4": 0.82, "bf16": 0.18},
            quantized=(
                "MoE expert weights: packed FP4 payload + FP8 scales",
                "selected self-attention layers",
            ),
            retained=(
                "linear attention BF16",
                "router gates BF16",
                "embeddings BF16",
                "vision modules BF16",
                "lm_head BF16",
            ),
            notes="Top exact Qwen3.5-35B-A3B NVFP4 artifact by HF downloads when captured.",
        ),
        _nvfp4_profile(
            model_key="q122",
            source_repo="Sehyo/Qwen3.5-122B-A10B-NVFP4",
            source_revision="56a6bdda33285ba2d5688e4f71f6c714649497b4",
            source_downloads=198_104,
            storage_format_counts={
                "F32": 74_112,
                "BF16": 7_725_676_784,
                "F8_E4M3": 7_335_051_264,
                "U8": 58_680_410_112,
            },
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("Linear MoE/expert tensors: packed FP4 payload + FP8 scales",),
            retained=(
                "linear attention BF16",
                "router gates BF16",
                "visual modules BF16",
                "lm_head BF16",
            ),
            notes="Recipe targets Linear and ignores lm_head, router gates, shared expert gates, linear attention, and visual modules.",
        ),
        _nvfp4_profile(
            model_key="q397",
            source_repo="Sehyo/Qwen3.5-122B-A10B-NVFP4",
            source_revision="56a6bdda33285ba2d5688e4f71f6c714649497b4",
            source_downloads=198_104,
            source_kind="family",
            total_weight_bytes_override=265_101_993_628,
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("Qwen3.5 MoE Linear tensors by family proxy",),
            retained=(
                "linear attention BF16",
                "router gates BF16",
                "visual modules BF16",
                "lm_head BF16",
            ),
            notes="Family proxy until the larger Qwen3.5-397B safetensors headers are captured locally.",
        ),
        (
            ("kimi-k3", "mxfp4"),
            QuantizationProfile(
                precision_key="mxfp4",
                label="MXFP4",
                source_repo="moonshotai/Kimi-K3",
                source_revision="9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
                source_downloads=2_850,
                captured_at="2026-07-27",
                source_kind="exact",
                quant_algo="native MXFP4 QAT",
                kv_cache_format="FP8",
                kv_cache_bytes_per_elem=1.0,
                group_size=32,
                storage_format_counts={},
                # The report's 104.2B active count includes 48.62B active routed-
                # expert parameters; the remaining attention, latent projections,
                # shared experts, routers, and dense layer stay in BF16.
                compute_precision_shares={
                    "mxfp4": 0.466606256890595,
                    "bf16": 0.533393743109405,
                },
                quantized=(
                    "92 layers of routed MoE expert weights in MXFP4 with MXFP8 activations",
                ),
                retained=(
                    "attention and Block AttnRes projections BF16",
                    "latent MoE projections, shared experts, and routers BF16",
                    "dense layer, embeddings, MoonViT-V2, projector, and lm_head BF16",
                ),
                # Exact aggregate from the release's 96-shard safetensors index.
                total_weight_bytes_override=1_560_860_324_864,
                # Derived from the exact routed-expert geometry and the release
                # artifact: active experts use 0.53125 B/param; all other active
                # weights average 1.998 B/param.
                active_weight_bytes_per_param_override=1.313609348872837,
                notes=(
                    "Exact 96-shard release footprint. Only routed expert weights are MXFP4; "
                    "all non-expert components remain in higher precision per the technical report."
                ),
            ),
        ),
        (
            ("kimi-k3.1-pro", "mxfp4"),
            QuantizationProfile(
                precision_key="mxfp4",
                label="MXFP4",
                source_repo="moonshotai/Kimi-K3.1-Pro",
                source_revision="6d0a0202956796543364d666ab19c6ad1a494ee1",
                source_downloads=797,
                captured_at="2026-11-04",
                source_kind="exact",
                quant_algo="native MXFP4 QAT",
                kv_cache_format="FP8",
                kv_cache_bytes_per_elem=1.0,
                group_size=32,
                storage_format_counts={},
                # 92 MoE layers × 16 active experts × 3 matrices × 3584 × 3072
                # divided by the vendor's rounded 104B active parameter count.
                compute_precision_shares={
                    "mxfp4": 0.4675035766153846,
                    "bf16": 0.5324964233846154,
                },
                quantized=("92 layers of routed MoE expert weights MXFP4",),
                retained=(
                    "KDA, gated DSA/indexer, and Block AttnRes higher precision",
                    "latent/shared experts, routers, dense layer and multimodal tower higher precision",
                ),
                total_weight_bytes_override=1_561_217_377_280,
                active_weight_bytes_per_param_override=1.313354121846154,
                notes=(
                    "Exact 96-shard checkpoint footprint. Active traffic is an estimate: "
                    "0.53125 bytes per routed-expert parameter (MXFP4 + group-32 scales), "
                    "remaining active parameters conservatively BF16. "
                    "104B active is vendor-rounded. DSA index cache is separately FP8."
                ),
            ),
        ),
        _nvfp4_profile(
            model_key="k25",
            source_repo="nvidia/Kimi-K2.5-NVFP4",
            source_revision="0fd0a5e6879298d3476e3b61852a79792a35ae3d",
            source_downloads=1_227_250,
            total_weight_bytes_override=590_850_735_131,
            compute_precision_shares={"nvfp4": 0.80, "fp8": 0.10, "bf16": 0.10},
            quantized=("MoE experts NVFP4", "selected dense projections FP8"),
            retained=("self-attention BF16", "vision/projector modules BF16", "lm_head BF16"),
            notes="HF quant config is mixed precision with NVFP4 experts and FP8 dense projections; bytes use repository storage.",
        ),
        _nvfp4_profile(
            model_key="inkling",
            source_repo="thinkingmachines/Inkling-NVFP4",
            source_revision="d11961f515e883e37796edb9dd6ec1bf0e0e8212",
            source_downloads=4,
            storage_format_counts={
                "I64": 378,
                "F32": 48_704,
                "BF16": 39_160_185_992,
                "F8_E4M3": 57_076_088_832,
                "U8": 456_608_710_656,
            },
            compute_precision_shares={"nvfp4": 0.82, "fp8": 0.10, "bf16": 0.08},
            quantized=("MoE/feed-forward tensors: packed NVFP4 payload + FP8 scales",),
            retained=(
                "attention and SConv tensors BF16/FP8",
                "routers BF16",
                "multimodal towers BF16",
                "lm_head BF16",
            ),
            notes="Exact base-checkpoint repository storage; excludes the optional 10.5 GB MTP drafter artifact.",
        ),
        _nvfp4_profile(
            model_key="minimax25",
            source_repo="nvidia/MiniMax-M2.5-NVFP4",
            source_revision="b6220d658389629b9d507d4b2bb314f41fea7898",
            source_downloads=137_435,
            storage_format_counts={
                "BF16": 1_278_796_288,
                "F32": 2_730_491_904,
                "F8_E4M3": 14_042_529_792,
                "U8": 112_340_238_336,
            },
            compute_precision_shares={"nvfp4": 0.86, "bf16": 0.14},
            quantized=("MoE/feed-forward weights: packed FP4 payload + FP8 scales",),
            retained=("self-attention BF16", "MoE gates BF16", "lm_head BF16"),
        ),
        _nvfp4_profile(
            model_key="minimax27",
            source_repo="nvidia/MiniMax-M2.7-NVFP4",
            source_revision="e79701cb1f9dce8fe5395b9ed2b20170beebecde",
            source_downloads=195_984,
            storage_format_counts={
                "BF16": 1_278_796_288,
                "F32": 2_730_491_904,
                "F8_E4M3": 14_042_529_792,
                "U8": 112_340_238_336,
            },
            compute_precision_shares={"nvfp4": 0.86, "bf16": 0.14},
            quantized=("MoE/feed-forward weights: packed FP4 payload + FP8 scales",),
            retained=("self-attention BF16", "MoE gates BF16", "lm_head BF16"),
        ),
        _nvfp4_profile(
            model_key="minimax3",
            source_repo="nvidia/MiniMax-M3-NVFP4",
            source_revision="901464083161bf8612a29ff7ad29914cd4ab4a85",
            source_downloads=0,
            total_weight_bytes_override=250_103_762_320,
            compute_precision_shares={"nvfp4": 0.86, "bf16": 0.14},
            quantized=("MoE/feed-forward weights: packed FP4 payload + FP8 scales",),
            retained=(
                "attention, routing-sensitive tensors, embeddings, multimodal modules, and lm_head in higher precision",
            ),
            notes="Exact 88-shard official artifact footprint. The 86/14 compute split is a MiniMax-family planning proxy pending tensor-header classification.",
            captured_at="2026-06-26",
        ),
        _nvfp4_profile(
            model_key="nvidia-nemotron-3-embed-1b",
            source_repo="nvidia/Nemotron-3-Embed-1B-NVFP4",
            source_revision="c01600056187dba44bd712346cedb1e57fa50220",
            source_downloads=0,
            total_weight_bytes_override=1_027_789_672,
            compute_precision_shares={"nvfp4": 1.0},
            quantized=("encoder linear weights: packed NVFP4 payload + FP8 scales",),
            retained=(
                "normalization, embedding, and pooling-sensitive tensors in higher precision",
            ),
            notes="Exact official artifact footprint captured from the safetensors index; download count was not used as provenance.",
            captured_at="2026-07-16",
        ),
        _nvfp4_profile(
            model_key="nem3s",
            source_repo="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
            source_revision="4f0cf9daaeb7a4d5e23f80a00e7ed15f0e03caf6",
            source_downloads=1_017_905,
            storage_format_counts={
                "F32": 20_992,
                "BF16": 6_020_553_728,
                "F8_E4M3": 11_873_353_728,
                "U8": 56_382_455_808,
            },
            compute_precision_shares={"nvfp4": 0.82, "fp8": 0.08, "bf16": 0.10},
            quantized=("latent-MoE experts NVFP4", "some dense mixer projections FP8"),
            retained=("attention and routing-sensitive tensors BF16",),
            notes="HF quant config is mixed precision and KV cache FP8.",
        ),
        _nvfp4_profile(
            model_key="nem3n",
            source_repo="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
            source_revision="ce1b118ae66ec705d02c241525192832eb045fd3",
            source_downloads=532_640,
            storage_format_counts={
                "F32": 7_916_416,
                "BF16": 1_078_212_032,
                "F8_E4M3": 1_905_738_240,
                "U8": 15_245_905_920,
            },
            compute_precision_shares={"nvfp4": 0.82, "bf16": 0.18},
            quantized=("latent-MoE experts NVFP4",),
            retained=("routing-sensitive and attention tensors BF16",),
        ),
        _nvfp4_profile(
            model_key="nem3no",
            source_repo="nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4",
            source_revision="dc5f0b0bfddf8b6e0f5891475be9af05b80126fe",
            source_downloads=1_281_803,
            storage_format_counts={
                "F32": 7_916_416,
                "BF16": 2_217_567_168,
                "F8_E4M3": 3_251_232_768,
                "U8": 14_687_404_032,
            },
            compute_precision_shares={"nvfp4": 0.76, "bf16": 0.24},
            quantized=("language latent-MoE experts NVFP4",),
            retained=(
                "omni/multimodal towers BF16",
                "routing-sensitive and attention tensors BF16",
            ),
        ),
        _nvfp4_profile(
            model_key="glm5",
            source_repo="nvidia/GLM-5-NVFP4",
            source_revision="dc54ff55a7e9e71b85db953d8bc22eca894b44c6",
            source_downloads=107_715,
            storage_format_counts={
                "BF16": 25_577_755_904,
                "U8": 364_143_181_824,
                "F8_E4M3": 45_517_897_728,
                "F32": 19_456,
            },
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("GLM MoE expert tensors NVFP4",),
            retained=("dense/routing-sensitive tensors BF16",),
        ),
        _nvfp4_profile(
            model_key="glm51",
            source_repo="nvidia/GLM-5-NVFP4",
            source_revision="dc54ff55a7e9e71b85db953d8bc22eca894b44c6",
            source_downloads=107_715,
            source_kind="family",
            storage_format_counts={
                "BF16": 25_577_755_904,
                "U8": 364_143_181_824,
                "F8_E4M3": 45_517_897_728,
                "F32": 19_456,
            },
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("GLM MoE expert tensors NVFP4 by family proxy",),
            retained=("dense/routing-sensitive tensors BF16",),
        ),
        _nvfp4_profile(
            model_key="glm52",
            source_repo="nvidia/GLM-5-NVFP4",
            source_revision="dc54ff55a7e9e71b85db953d8bc22eca894b44c6",
            source_downloads=107_715,
            source_kind="family",
            storage_format_counts={
                "BF16": 25_577_755_904,
                "U8": 364_143_181_824,
                "F8_E4M3": 45_517_897_728,
                "F32": 19_456,
            },
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("GLM-5 expert tensors NVFP4 by family proxy",),
            retained=("IndexShare/MTP and routing-sensitive tensors BF16",),
        ),
    ]
)

# Retired artifact data stays recoverable with the retirement record, but cannot
# leak into current placement, UI, or source-quality checks.
ARCHIVED_QUANTIZATION_PROFILES = {
    key: profile
    for key, profile in MODEL_QUANTIZATION_PROFILES.items()
    if key[0] in ARCHIVED_MODELS
}

# Exact released artifacts captured 2026-10-17. Storage and compute formats
# are deliberately separate; custom-kernel performance remains a proxy.
MODEL_QUANTIZATION_PROFILES.update(
    dict(
        [
            _artifact_profile(
                model_key="beam-1.0-501b-a23b",
                precision_key="bf16",
                label="Official BF16",
                source_repo="reflection/Beam-1.0-501B-A23B",
                source_revision="78f8f654d40a40919b8e9954b40dd879ecb9a692",
                total_weight_bytes=1002663700352,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed storage. Compute shares are conservative tensor-role proxies, not measured throughput.",
                quant_algo="Official BF16",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="beam-1.0-501b-a23b",
                precision_key="fp8",
                label="Official FP8",
                source_repo="reflection/Beam-1.0-501B-A23B-FP8",
                source_revision="077872da1757aa43e0330ab924b834825c54ecbc",
                total_weight_bytes=503276437376,
                compute_precision_shares={"fp8": 0.97, "bf16": 0.03},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed storage. Compute shares are conservative tensor-role proxies, not measured throughput.",
                quant_algo="Official FP8",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="beam-1.0-501b-a23b",
                precision_key="nvfp4",
                label="Official NVFP4",
                source_repo="reflection/Beam-1.0-501B-A23B-NVFP4",
                source_revision="3bd1dccf13c8f7aa3d6732c5aaa48ba107a2c086",
                total_weight_bytes=293616910208,
                compute_precision_shares={"nvfp4": 0.92, "bf16": 0.08},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed storage. Compute shares are conservative tensor-role proxies, not measured throughput.",
                quant_algo="Official NVFP4",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="mimo-v2.6-flash-rl",
                precision_key="mxfp4",
                label="Official mixed MXFP4",
                source_repo="XiaomiMiMo/MiMo-V2.6-Flash-RL",
                source_revision="dcd3fd83fb181622fbc606fbb1709901982a62c2",
                total_weight_bytes=172923364096,
                compute_precision_shares={"mxfp4": 0.85, "fp8": 0.1, "bf16": 0.05},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact checkpoint index includes packed weights/scales, retained tensors, modality modules and draft tensors. Compute shares are explicit uncalibrated proxies.",
                quant_algo="Official mixed MXFP4",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="mimo-v2.6-pro-rl",
                precision_key="mxfp4",
                label="Official mixed MXFP4",
                source_repo="XiaomiMiMo/MiMo-V2.6-Pro-RL",
                source_revision="b61f21852680ee02a29e946e18cf8697f4844061",
                total_weight_bytes=566027990784,
                compute_precision_shares={"mxfp4": 0.85, "fp8": 0.1, "bf16": 0.05},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact checkpoint index includes packed weights/scales, retained tensors, modality modules and draft tensors. Compute shares are explicit uncalibrated proxies.",
                quant_algo="Official mixed MXFP4",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="mimo-v2.6-distill-qwen-9b",
                precision_key="bf16",
                label="Official BF16",
                source_repo="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
                source_revision="2367e865d009c13ac81713a2878291d33ab28177",
                total_weight_bytes=18819627488,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="",
                quant_algo="Official BF16",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="ternary-bonsai-2-2b",
                precision_key="bf16",
                label="Ternary PTQ1_0 + Q8 vision",
                source_repo="prism-ml/Ternary-Bonsai-2-2B-gguf",
                source_revision="683f7be2629342a50987627b40881e54761a2430",
                total_weight_bytes=793847808,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact GGUF file sizes including headers, FP32 state tensors, scales and Q8 vision projector. Canonical bf16 key selects the native packed artifact with BF16 compute proxy; this is not BF16 storage or an FP4 tensor-core benchmark.",
                quant_algo="Ternary PTQ1_0 + Q8 vision",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
                container="gguf",
                scheme=QuantizationScheme("TERNARY PTQ1_0", (), "FP16 group scales; Q8 vision"),
                storage_evidence="exact complete GGUF files including headers and Q8 vision projector",
            ),
            _artifact_profile(
                model_key="ternary-bonsai-2-4b",
                precision_key="bf16",
                label="Ternary PTQ1_0 + Q8 vision",
                source_repo="prism-ml/Ternary-Bonsai-2-4B-gguf",
                source_revision="8d6557168168f91ea6697a4a49ed2ef622b53adb",
                total_weight_bytes=1316444544,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact GGUF file sizes including headers, FP32 state tensors, scales and Q8 vision projector. Canonical bf16 key selects the native packed artifact with BF16 compute proxy; this is not BF16 storage or an FP4 tensor-core benchmark.",
                quant_algo="Ternary PTQ1_0 + Q8 vision",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
                container="gguf",
                scheme=QuantizationScheme("TERNARY PTQ1_0", (), "FP16 group scales; Q8 vision"),
                storage_evidence="exact complete GGUF files including headers and Q8 vision projector",
            ),
            _artifact_profile(
                model_key="ternary-bonsai-2-9b",
                precision_key="bf16",
                label="Ternary PTQ1_0 + Q8 vision",
                source_repo="prism-ml/Ternary-Bonsai-2-9B-gguf",
                source_revision="5b2abb02362efbed46bbe204014b02837778b2c2",
                total_weight_bytes=2621716640,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact GGUF file sizes including headers, FP32 state tensors, scales and Q8 vision projector. Canonical bf16 key selects the native packed artifact with BF16 compute proxy; this is not BF16 storage or an FP4 tensor-core benchmark.",
                quant_algo="Ternary PTQ1_0 + Q8 vision",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
                container="gguf",
                scheme=QuantizationScheme("TERNARY PTQ1_0", (), "FP16 group scales; Q8 vision"),
                storage_evidence="exact complete GGUF files including headers and Q8 vision projector",
            ),
            _artifact_profile(
                model_key="ternary-bonsai-2-27b",
                precision_key="bf16",
                label="Ternary PTQ1_0 + Q8 vision",
                source_repo="prism-ml/Ternary-Bonsai-2-27B-gguf",
                source_revision="b072e1d3b35a0a630cece372c2127528e0994386",
                total_weight_bytes=6575895904,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact GGUF file sizes including headers, FP32 state tensors, scales and Q8 vision projector. Canonical bf16 key selects the native packed artifact with BF16 compute proxy; this is not BF16 storage or an FP4 tensor-core benchmark.",
                quant_algo="Ternary PTQ1_0 + Q8 vision",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
                container="gguf",
                scheme=QuantizationScheme("TERNARY PTQ1_0", (), "FP16 group scales; Q8 vision"),
                storage_evidence="exact complete GGUF files including headers and Q8 vision projector",
            ),
            _artifact_profile(
                model_key="nemotron35-super-vl",
                precision_key="bf16",
                label="Official BF16",
                source_repo="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
                source_revision="1f8953f7f0935358e3605150d22bc15df062061c",
                total_weight_bytes=248906833960,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed resident bytes including modality modules and retained tensors. Canonical bf16 compute proxy; IQ2 is not an FP4 tensor-core format.",
                quant_algo="Official BF16",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="nemotron35-bolt-74b",
                precision_key="bf16",
                label="Official IQ2 + BF16 vision",
                source_repo="nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB",
                source_revision="c6cc2e8ffa353403213d6b9b18aaf8eb684d705a",
                total_weight_bytes=24079678824,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed resident bytes including modality modules and retained tensors. Canonical bf16 compute proxy; IQ2 is not an FP4 tensor-core format.",
                quant_algo="Official IQ2 + BF16 vision",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
                scheme=QuantizationScheme("IQ2", (), "checkpoint-specific mixed scales"),
            ),
            _artifact_profile(
                model_key="muse-spark-open-816b-a42b",
                precision_key="bf16",
                label="Official BF16",
                source_repo="meta-models/Muse-Spark-Open-816B-A42B",
                source_revision="0fb02478b02565b2ce7fc57e6051c91172774ac9",
                total_weight_bytes=1644333137920,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact public Hub dtype counts including FP32 tensors; checkpoint config is gated. Full-global KV proxy.",
                quant_algo="Official BF16",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="muse-spark-open-816b-a42b",
                precision_key="nvfp4",
                label="Official NVFP4",
                source_repo="meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
                source_revision="4239e4db19376904f2e82c167e78f70abb5455fe",
                total_weight_bytes=533010718720,
                compute_precision_shares={"nvfp4": 0.85, "bf16": 0.15},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact public Hub physical dtype counts include packed payloads, scales, retained BF16 and FP32 tensors; compute shares are conservative proxies.",
                quant_algo="Official NVFP4",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
        ]
    )
)

MODEL_QUANTIZATION_PROFILES = {
    key: profile
    for key, profile in MODEL_QUANTIZATION_PROFILES.items()
    if key[0] not in ARCHIVED_MODELS
}


for _compat_key in ("deepseek-v4-pro", "deepseek-v4-flash"):
    _profile = MODEL_QUANTIZATION_PROFILES[(_compat_key, "nvfp4")]
    MODEL_QUANTIZATION_PROFILES[(_compat_key, "nvfp4")] = replace(
        _profile, storage_evidence="source-size lower bound; converted scale overhead unmeasured"
    )

MODEL_QUANTIZATION_PROFILES = {
    key: replace(profile, active_traffic_evidence="geometry-derived mixed active-weight estimate")
    if profile.active_weight_bytes_per_param_override is not None
    else profile
    for key, profile in MODEL_QUANTIZATION_PROFILES.items()
}

MODEL_ARTIFACT_PROFILES = {
    (model_key, profile.artifact_id): profile
    for (model_key, _precision), profile in MODEL_QUANTIZATION_PROFILES.items()
}


def get_quantization_profile(model_key: str, prec: str) -> QuantizationProfile | None:
    return MODEL_QUANTIZATION_PROFILES.get((model_key, normalize_precision(prec)))
