"""Data model class."""

import math
from dataclasses import dataclass

from data.checkpoints import ARCHIVED_QUANTIZATION_PROFILES as ARCHIVED_QUANTIZATION_PROFILES
from data.checkpoints import MODEL_ARTIFACT_PROFILES as MODEL_ARTIFACT_PROFILES
from data.checkpoints import MODEL_QUANTIZATION_PROFILES as MODEL_QUANTIZATION_PROFILES
from data.checkpoints import QUANTIZATION_CAPTURED_AT as QUANTIZATION_CAPTURED_AT
from data.checkpoints import _artifact_profile as _artifact_profile
from data.checkpoints import _nvfp4_profile as _nvfp4_profile
from data.checkpoints import get_quantization_profile

from .deepseek_spark import SPARK_RECIPES, SparkRecipe
from .hybrid_moe import HybridMoE
from .local_deployments import LOCAL_RECIPES, LocalRecipe
from .model_sources import UNPUBLISHED_MODEL_ARCHITECTURE_SOURCES
from .specs import (
    PRECISION_SPECS,
    QuantizationProfile,
    WeightComponent,
    WeightMemory,
    bytes_per_param,
    kv_cache_bytes_per_elem,
    normalize_precision,
)


@dataclass(frozen=True)
class TransducerProfile:
    """Recurrent predictor and joint head following a subsampled acoustic encoder."""

    predictor_params: int
    joint_params: int
    hidden: int
    layers: int
    vocabulary: int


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
    # Rates are positions per audio second. Output steps include any padding.
    audio_chunk_seconds: float = 0.0
    audio_frame_rate: float = 0.0
    audio_embedding_rate: float = 0.0
    decoder_params: float = 0.0
    cross_attention: bool = False
    # (parameter-equivalent work, input frames/s, attention layers), before subsampling.
    audio_encoder_stages: tuple[tuple[float, float, int], ...] = ()
    # Streaming caches are independent of decoder history and current chunk size.
    encoder_cache_frames: int = 0
    encoder_conv_frames: int = 0
    lookahead_frames: int = 0
    decoder_window: int = 0
    cross_cache_frames: int = 0
    transducer: TransducerProfile | None = None
    # An accumulated-audio wrapper reruns the prefix at every update.
    update_seconds: float = 0.0
    rollback_tokens: int = 0
    # Equal-weight transcript lengths for uncertain offline workloads (tokens/s).
    transcript_rates: tuple[float, ...] = ()
    audio_codebooks: int = 0
    # Separate parallel diarization encoder (parameters, layers, width).
    diarization: tuple[int, int, int] | None = None
    ssm_state_size: int = 0
    h100_reference_streams: int = 0
    # Separate loader companion. It is never cast with the decoder or read
    # once per output token. Its own preprocessing time needs calibration.
    tokenizer_resident_bytes: int = 0
    single_device: bool = False

    @property
    def output_unit(self) -> str:
        if self.transducer:
            return "emitted symbols/s"
        return "transcript tokens/s" if self.decoder_params else "encoder frames/s"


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
    # Text-only active parameters include the input table. Zero falls back to
    # the model's active inventory when no finer component split is published.
    vocab_size: int = 0
    text_params: int = 0
    locate_params: int = 0  # additional resident adapter/head used only for spans
    max_questions: int = 0  # zero means no published limit

    def supports_request(self, primitive: str, questions: int, options: int) -> bool:
        """Check the complete request before scheduling any forward passes."""
        return (
            primitive in self.task_primitives
            and questions >= 1
            and (not self.max_questions or questions <= self.max_questions)
            and (primitive != "span_extraction" or questions <= 128)
            and options >= max(2, self.min_options)
            and (not self.max_options or options <= self.max_options)
        )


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
    vocab_size: int = 0
    text_params: int = 0  # active text inventory including input table and projections
    pooled_projection_params: int = 0  # applied once per input, after pooling
    # Serving defaults remain in max_sequence_length for placement and economics.
    extended_sequence_length: int = 0
    eager_attention: bool = False

    def input_limit(self, *, query: bool = False, extended_context: bool = False) -> int:
        if query and self.query_length:
            return self.query_length
        if extended_context and self.extended_sequence_length:
            return self.extended_sequence_length
        return min(self.max_sequence_length, self.document_length or self.max_sequence_length)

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


# One persistent ID per draft choice on a target. Older scenarios can
# replay n-gram lookup. New choices require model-specific evidence.
# Prefer measured prefix survival, then a geometric fit to the mean
# emitted length at that depth. Remaining depths use explicit priors.
SPEC_METHODS: tuple[str, ...] = (
    "mtp",
    "eagle3",
    "eagle3-nvidia",
    "eagle3-v3",
    "mtp-v2",
    "dspark-stable",
    "lilicorr",
    "eagle",
    "dflash",
    "dflash2",
    "dfly2",
    "dspark",
    "dspine",
    "qwen35-4b",
    "qwen35-08b",
    "llama32-1b",
    "ngram",
)


@dataclass(frozen=True)
class DraftRecurrentState:
    """Gated DeltaNet layers in a standalone drafter, independent of the target."""

    layers: int
    value_heads: int
    key_heads: int
    head_dim: int
    conv_kernel: int
    matrix_bytes: int = 4
    conv_bytes: int = 2


@dataclass(frozen=True)
class DraftTensorGroups:
    """DSpark matrix subsets. Lookup tables and the shared BF16 head are distinct."""

    shared_head_params: int
    lookup_params: int
    lookup_width: int
    prefill_params: int
    prefill_bytes: int
    routed_params: int = 0
    routed_bytes: int = 0


@dataclass(frozen=True)
class SpeculativeProfile:
    label: str
    method: str  # persistent ID, unique among the target’s available profiles
    draft_params: float  # parameters in the drafter, excluding shared target tensors
    draft_layers: int  # draft KV layers; 0 for ngram
    parallel_draft: bool  # True: whole block in one pass (DFlash); False: k autoregressive passes
    default_k: int  # default number of speculative tokens per cycle
    acceptance_alpha: float  # per-token acceptance at the default depth
    kv_overhead: float  # draft KV cache as a fraction of target KV bytes per token
    source: str
    note: str
    # Attached draft checkpoints keep their own storage precision. Native MTP
    # modules may leave this at zero to inherit the target checkpoint format.
    exact_weight_bytes: float = 0.0
    # Active draft work includes shared projections and only the selected experts.
    # Zero means the resident count is also the active count.
    active_params: float = 0.0
    # Empty preserves the generic 1..32 planner range. Non-empty profiles encode
    # the only depths that are supported or calibrated well enough for Auto mode.
    supported_ks: tuple[int, ...] = ()
    # Optional per-depth alpha fits prevent extrapolating one measured accept
    # length across structurally different draft depths.
    acceptance_alpha_by_k: tuple[tuple[int, float], ...] = ()
    # Resident bytes by precision for separate modules. Hybrid MTP instead
    # records its single-token reads here and derives residency from topology.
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
    weights_in_target: bool = False
    # Sparse attention keeps the full history and reads the index plus top-k KV.
    draft_sparse_top_k: int = 0
    draft_index_bytes_per_token: int = 0
    draft_query_heads: int = 0
    draft_output_params: int = 0
    draft_max_context: int = 0
    draft_recurrent: DraftRecurrentState | None = None
    draft_joint_kv: bool = False
    draft_tensors: DraftTensorGroups | None = None
    # Full-context layers among otherwise sliding layers. Shared KV is read
    # during drafting but occupies no additional cache.
    draft_full_layers: int = 0
    shares_target_kv: bool = False
    draft_embedding_params: int = 0  # indexed BF16 input rows, excluded from dense reads
    shared_output_params: int = 0  # charge the shared BF16 logits projection only on decode
    # An attached checkpoint's Hub counter excludes target downloads.
    downloads_30d: int | None = None
    acceptance_measured: bool = False
    evidence_url: str = ""
    # Optional native modules may retain high precision in a quantized target.
    routed_bytes_by_precision: tuple[tuple[str, int], ...] = ()
    draft_expert_share: float = 0.0
    sequential_stages: int = 1  # MiMo advances one distinct module per proposal
    bundled_precisions: tuple[str, ...] = ()

    def measured_at(self, k: int) -> bool:
        if not self.acceptance_measured:
            return False
        if self.acceptance_alpha_by_k:
            return k in dict(self.acceptance_alpha_by_k)
        return k == self.default_k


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
    "No draft weights or KV. Acceptance is an unmeasured workload prior. Repeated prompt "
    "spans can help, but runtime support and actual overlap need verification.",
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
    # Gated Delta Product (GDP) projects one K/V pair per update, sharing
    # one rectangular recurrent matrix across all updates for a token.
    linear_attention_delta_steps: int = 0
    hybrid_moe: HybridMoE | None = None
    # Some releases specify separate served limits below the positional ceiling.
    max_input_tokens: int = 0
    max_output_tokens: int = 0

    @property
    def local_recipe(self) -> LocalRecipe | None:
        return LOCAL_RECIPES.get((self.key, self.selected_artifact_id))

    @property
    def local_capacity_proxy(self) -> bool:
        """True when a hosted release has no public local checkpoint."""
        return self.key in UNPUBLISHED_MODEL_ARCHITECTURE_SOURCES

    @property
    def pipeline_blocks(self) -> int:
        """Indivisible pipeline units, grouping a mixer with its feed-forward sublayer."""
        return self.hybrid_moe.blocks if self.hybrid_moe else self.layers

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
        if self.text_only_artifact:
            capabilities = capabilities - {"images"}
        if (
            not self.is_asr_model
            and not self.is_embedding_model
            and not self.is_decision_model
            and self.max_context_tokens >= 131072
            and (not self.max_input_tokens or self.max_input_tokens >= 131072)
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
        if self.is_asr_model or self.is_embedding_model or self.is_decision_model:
            return ()
        # Legacy scenarios can still resolve the hosted UltraSpeed draft
        # and MiniMax's config-only head. Neither has a local weight release.
        legacy = {"mimo-v2.5-pro": "dflash", "minimax3": "mtp"}.get(self.key)
        if legacy:
            return tuple(p for p in self.speculative_profiles if p.method != legacy)
        return self.speculative_profiles

    def spec_profile(self, selection: str) -> SpeculativeProfile | None:
        """Resolve the same persistent choice in the UI, imports, API and engine."""
        # Replay older scenarios without advertising prompt lookup for every target.
        if self.is_asr_model or self.is_embedding_model or self.is_decision_model:
            return None
        if selection == "ngram":
            return NGRAM_SPECULATIVE_PROFILE
        if self.key == "qwen38-27b" and selection == "draft_model":
            # Old scenarios always executed the first standalone drafter.
            selection = "qwen35-4b"
        return next((p for p in self.speculative_profiles if p.method == selection), None)

    @property
    def size_label(self) -> str:
        def fmt_params(params: float) -> str:
            b = params / 1e9
            if b >= 1000:
                return f"{b / 1000:.1f}T"
            if b < 1:
                return f"{b:.2f}".rstrip("0").rstrip(".") + "B"
            if b < 10:
                return f"{b:.1f}".rstrip("0").rstrip(".") + "B"
            return f"{b:.0f}B"

        total = fmt_params(self.total_params)
        if self.is_moe:
            return f"{total}-A{fmt_params(self.active_params)}"
        return total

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
    def linear_attention_state_width(self) -> int:
        if self.realtime_profile and self.realtime_profile.ssm_state_size:
            return self.realtime_profile.ssm_state_size
        return self.linear_attention_k_head_size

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
        if self.hybrid_moe:
            return self.hybrid_moe.stage_bytes(
                self.hidden_size, 1, 1, self.weight_bytes_per_param(prec)
            )[0]
        return self.total_params * self.weight_bytes_per_param(prec)

    @property
    def spark_recipe(self) -> SparkRecipe | None:
        return SPARK_RECIPES.get((self.key, self.selected_artifact_id))

    @property
    def tensorfold(self) -> SparkRecipe | None:
        """Compatibility accessor for TensorFold consumers."""
        recipe = self.spark_recipe
        return recipe if recipe and recipe.runtime == "TensorFold" else None

    @property
    def system_ram_weight_bytes(self) -> float:
        """Host table storage per model copy, excluding runtime/loader overhead."""
        if self.spark_recipe:
            return 0.0
        return self.conditional_memory_weight_bytes if self.conditional_memory_on_host else 0.0

    def host_weight_bytes(self, prec: str) -> float:
        """Precision-specific host table storage per model copy (e.g. FP8 vs BF16 N-gram table)."""
        if not self.conditional_memory_on_host:
            return 0.0
        profile = self.quantization_profile(prec)
        if profile is not None and profile.host_weight_bytes_override is not None:
            return profile.host_weight_bytes_override
        return self.system_ram_weight_bytes

    def conversion_bpp(self, prec: str) -> float | None:
        """None keeps native mixed storage. Explicit expansion overrides it."""
        if self.execution_backend == "expanded":
            return 2.0
        if normalize_precision(prec) == self.native_precision_key:
            return None
        return self.weight_bytes_per_param(prec)

    def gpu_weight_bytes(self, prec: str) -> float:
        """Resident GPU weights, excluding separately provisioned host tables."""
        recipe = self.spark_recipe
        if recipe and normalize_precision(prec) == recipe.profile.precision_key:
            return recipe.weights_per_rank * recipe.tp
        if self.hybrid_moe:
            return self.hybrid_moe.stage_bytes(self.hidden_size, 1, 1, self.conversion_bpp(prec))[0]
        companion = self.realtime_profile.tokenizer_resident_bytes if self.realtime_profile else 0
        resident = self.weight_bytes(prec) - self.host_weight_bytes(prec) + companion
        if (local := self.local_recipe) and prec == local.profile.precision_key:
            resident += local.repacked_bytes
        if (
            normalize_precision(prec) == self.native_precision_key
            and self.native_runtime_weight_bytes
            and self.selected_artifact_id != f"estimate:{self.native_precision_key}"
        ):
            resident = self.native_runtime_weight_bytes
        if self.execution_backend == "expanded":
            resident = max(
                resident,
                (
                    self.total_params
                    - (self.conditional_memory_params if self.conditional_memory_on_host else 0)
                )
                * 2.0
                + companion,
            )
        profile = self.quantization_profile(prec)
        if profile and profile.resident_weight_floor_bytes:
            resident = max(resident, profile.resident_weight_floor_bytes)
        return resident

    def weight_memory(self, prec: str, *, gpu_bytes: float | None = None) -> WeightMemory:
        checkpoint = self.weight_bytes(prec)
        gpu = self.gpu_weight_bytes(prec) if gpu_bytes is None else gpu_bytes
        host = self.host_weight_bytes(prec)
        companion = self.realtime_profile.tokenizer_resident_bytes if self.realtime_profile else 0
        repacking = max(0.0, gpu + host - companion - checkpoint)
        return WeightMemory(
            checkpoint,
            gpu,
            host,
            repacking,
            max(checkpoint, gpu + host),
        )

    def compute_shares(self, prec: str, phase: str = "decode") -> dict[str, float]:
        profile = self.quantization_profile(prec)
        if self.hybrid_moe:
            if self.conversion_bpp(prec) is not None:
                fmt = "bf16" if self.execution_backend == "expanded" else normalize_precision(prec)
                return {fmt: 1.0}
            bf, fp, routed = self.hybrid_moe.stages(1)[0].matrices(
                1, self.moe_active_experts / self.moe_routed_experts
            )
            if phase != "prefill":
                bf += self.hidden_size * self.hybrid_moe.vocab_size
            total = bf + fp + routed
            return {
                key: n / total for key, n in (("bf16", bf), ("fp8", fp), ("mxfp4", routed)) if n
            }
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
        if self.hybrid_moe and phase != "prefill":
            params = self.prefill_active_params + self.hidden_size * self.hybrid_moe.vocab_size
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
        if (
            self.recurrent_precision == "legacy"
            and self.realtime_profile
            and self.realtime_profile.ssm_state_size
        ):
            return 4.0
        if self.recurrent_precision == "legacy":
            return self.kv_cache_bytes_per_elem(prec)
        return 2.0 if self.recurrent_precision == "bf16" else 4.0

    def convolution_bytes_per_elem(self, prec: str) -> float:
        if self.realtime_profile and self.realtime_profile.ssm_state_size:
            return 2.0
        return self.kv_cache_bytes_per_elem(prec) if self.recurrent_precision == "legacy" else 2.0

    def quantization_profile(self, prec: str) -> QuantizationProfile | None:
        if self.selected_artifact_id:
            selected = MODEL_ARTIFACT_PROFILES.get((self.key, self.selected_artifact_id))
            if selected is not None and selected.precision_key == normalize_precision(prec):
                return selected
            if self.selected_artifact_id == f"estimate:{normalize_precision(prec)}":
                return None
        return get_quantization_profile(self.key, prec)

    @property
    def text_only_artifact(self) -> bool:
        # The unconfigured family still advertises all available modalities.
        profile = MODEL_ARTIFACT_PROFILES.get((self.key, self.selected_artifact_id))
        return bool(profile and profile.text_only)

    def weight_precision_display(self, prec: str, fallback: str = "") -> str:
        """Distinguish checkpoint storage from the compatibility precision slot."""
        profile = self.quantization_profile(prec)
        if profile and self.local_recipe and profile.artifact_id == self.selected_artifact_id:
            return profile.label
        if profile and (self.is_embedding_model or self.is_decision_model):
            if set(profile.storage_format_counts) == {"F32"}:
                return "FP32"
            if set(profile.storage_format_counts) == {"F16"}:
                return "FP16"
        if profile and profile.format_scheme.encoding == "TERNARY PTQ1_0":
            return "PTQ1_0 text" if profile.text_only else "PTQ1_0 + Q8 vision"
        if profile and profile.format_scheme.encoding == "MLX 2-bit g128":
            return "MLX 2-bit"
        if profile and profile.format_scheme.encoding.startswith("Q4_K_M"):
            return "Q4_K_M"
        if profile and (self.spark_recipe or profile.format_scheme.encoding == "EXL3"):
            return profile.label
        if profile and (
            "INT" in profile.format_scheme.encoding or profile.format_scheme.encoding == "IQ4_NL"
        ):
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
