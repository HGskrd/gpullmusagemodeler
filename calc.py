"""Public imports retained for existing planner integrations."""

from domain.distributions import aligned_dist as _aligned_dist
from domain.distributions import avg_dist as avg_dist
from domain.distributions import dist_percentile as dist_percentile
from domain.distributions import dist_share_leq as dist_share_leq
from domain.distributions import dist_stats as dist_stats
from domain.distributions import normalize_dist as normalize_dist
from domain.efficiency import EfficiencyParams as EfficiencyParams
from engine.inference.attention import _causal_attention_pairs as _causal_attention_pairs
from engine.inference.attention import (
    _compressed_attention_context_sum as _compressed_attention_context_sum,
)
from engine.inference.attention import _decode_attention_work as _decode_attention_work
from engine.inference.attention import _linear_attention_work as _linear_attention_work
from engine.inference.attention import _prefill_attention_work as _prefill_attention_work
from engine.inference.attention import _realtime_audio_encoder_work as _realtime_audio_encoder_work
from engine.inference.attention import _sparse_indexer_work as _sparse_indexer_work
from engine.inference.attention import context_supported as context_supported
from engine.inference.communication import _dense_tp_oh as _dense_tp_oh
from engine.inference.communication import _eff_collective_bw as _eff_collective_bw
from engine.inference.communication import _pp_boundary_oh as _pp_boundary_oh
from engine.inference.communication import communication_breakdown as communication_breakdown
from engine.inference.communication import physical_placement as physical_placement
from engine.inference.communication import pp_boundary_counts as _pp_boundary_counts
from engine.inference.constants import BATCH_AXIS_HEADROOM as BATCH_AXIS_HEADROOM
from engine.inference.constants import DATA_BATCH_SIZES as DATA_BATCH_SIZES
from engine.inference.constants import EMBEDDING_BATCH_SIZES as EMBEDDING_BATCH_SIZES
from engine.inference.constants import GPU_POWER_UTILIZATION as GPU_POWER_UTILIZATION
from engine.inference.constants import LATENT_UNLOCK_STEEPNESS as LATENT_UNLOCK_STEEPNESS
from engine.inference.constants import LONG_CTX_DCP_SEQ as LONG_CTX_DCP_SEQ
from engine.inference.constants import (
    MARGINAL_RECOMMENDATION_LIMIT as MARGINAL_RECOMMENDATION_LIMIT,
)
from engine.inference.constants import MAX_REALTIME_USERS as MAX_REALTIME_USERS
from engine.inference.constants import NIGHT_HOURS as NIGHT_HOURS
from engine.inference.constants import PROCESSING_PARETO_COLORS as PROCESSING_PARETO_COLORS
from engine.inference.constants import REALTIME_USER_SWEEP as REALTIME_USER_SWEEP
from engine.inference.constants import (
    SPEC_AUTO_K_PROBE_CONCURRENCY as SPEC_AUTO_K_PROBE_CONCURRENCY,
)
from engine.inference.constants import SPEC_DRAFT_LAUNCH_OVERHEAD_S as SPEC_DRAFT_LAUNCH_OVERHEAD_S
from engine.inference.constants import SPEC_MIN_BENEFICIAL_SPEEDUP as SPEC_MIN_BENEFICIAL_SPEEDUP
from engine.inference.constants import (
    SPEC_REJECTION_SYNC_OVERHEAD_S as SPEC_REJECTION_SYNC_OVERHEAD_S,
)
from engine.inference.constants import SPEC_SCHEDULER_OVERHEAD_S as SPEC_SCHEDULER_OVERHEAD_S
from engine.inference.constants import UNBOUNDED_BATCH as UNBOUNDED_BATCH
from engine.inference.constants import USER_EXP_SWEEP as USER_EXP_SWEEP
from engine.inference.decision import DecisionResult as DecisionResult
from engine.inference.decision import compute_decision as compute_decision
from engine.inference.decode import _compute_decode_core as _compute_decode_core
from engine.inference.decode import _decode_step_time as _decode_step_time
from engine.inference.decode import compute_decode as compute_decode
from engine.inference.decode import compute_decode_capacity as compute_decode_capacity
from engine.inference.decode import optimize_spec_k as optimize_spec_k
from engine.inference.embedding import _embedding_percentile as _embedding_percentile
from engine.inference.embedding import (
    _embedding_weighted_sequences as _embedding_weighted_sequences,
)
from engine.inference.embedding import compute_embedding as compute_embedding
from engine.inference.embedding import (
    compute_embedding_distribution as compute_embedding_distribution,
)
from engine.inference.embedding import embedding_doc_stats as embedding_doc_stats
from engine.inference.embedding import (
    embedding_output_bytes_per_input as embedding_output_bytes_per_input,
)
from engine.inference.embedding import (
    embedding_scratch_bytes_per_input as embedding_scratch_bytes_per_input,
)
from engine.inference.embedding import embedding_sequence_length as embedding_sequence_length
from engine.inference.embedding import embedding_vectors_per_input as embedding_vectors_per_input
from engine.inference.execution import ExecutionResolution as ExecutionResolution
from engine.inference.execution import gpu_flops as gpu_flops
from engine.inference.execution import gpu_supports_mxfp4 as gpu_supports_mxfp4
from engine.inference.execution import gpu_supports_nvfp4 as gpu_supports_nvfp4
from engine.inference.execution import model_gpu_flops as model_gpu_flops
from engine.inference.execution import operator_compute_seconds as operator_compute_seconds
from engine.inference.execution import resolve_execution as resolve_execution
from engine.inference.geometry import _KV_BYTES_CACHE as _KV_BYTES_CACHE
from engine.inference.geometry import _KV_ELEMS_CACHE as _KV_ELEMS_CACHE
from engine.inference.geometry import _LINEAR_STATE_CACHE as _LINEAR_STATE_CACHE
from engine.inference.geometry import _PP_PEAK_CACHE as _PP_PEAK_CACHE
from engine.inference.geometry import _REPLICA_KV_CACHE as _REPLICA_KV_CACHE
from engine.inference.geometry import _REPLICA_KV_CACHE_MAX as _REPLICA_KV_CACHE_MAX
from engine.inference.geometry import _attention_compression_ratios as _attention_compression_ratios
from engine.inference.geometry import _attention_row_flops_per_head as _attention_row_flops_per_head
from engine.inference.geometry import (
    _compressed_attention_main_read_rows as _compressed_attention_main_read_rows,
)
from engine.inference.geometry import _compressed_attention_rows as _compressed_attention_rows
from engine.inference.geometry import (
    _compressed_indexer_cache_bytes as _compressed_indexer_cache_bytes,
)
from engine.inference.geometry import _head_aligned_tp_shards as _head_aligned_tp_shards
from engine.inference.geometry import _kv_bytes_per_layer as _kv_bytes_per_layer
from engine.inference.geometry import _kv_elems_per_layer as _kv_elems_per_layer
from engine.inference.geometry import _kv_elems_per_layer_uncached as _kv_elems_per_layer_uncached
from engine.inference.geometry import _kv_heads_for_layer as _kv_heads_for_layer
from engine.inference.geometry import _kv_projection_count as _kv_projection_count
from engine.inference.geometry import _local_context_tokens as _local_context_tokens
from engine.inference.geometry import _peak_layer_work as _peak_layer_work
from engine.inference.geometry import (
    _per_replica_kv_cache_bytes_uncached as _per_replica_kv_cache_bytes_uncached,
)
from engine.inference.geometry import (
    _per_tp_linear_attention_state_bytes_uncached as _per_tp_linear_attention_state_bytes_uncached,
)
from engine.inference.geometry import _pp_bubble_multiplier as _pp_bubble_multiplier
from engine.inference.geometry import _pp_peak_fraction as _pp_peak_fraction
from engine.inference.geometry import _shared_sparse_attention_work as _shared_sparse_attention_work
from engine.inference.geometry import (
    _shared_sparse_global_cache_bytes as _shared_sparse_global_cache_bytes,
)
from engine.inference.geometry import _shared_sparse_index_rows as _shared_sparse_index_rows
from engine.inference.geometry import (
    _shared_sparse_local_cache_bytes as _shared_sparse_local_cache_bytes,
)
from engine.inference.geometry import _sparse_attention_context as _sparse_attention_context
from engine.inference.geometry import _split_attention_layers as _split_attention_layers
from engine.inference.geometry import (
    attention_kv_read_bytes_for_sequence as attention_kv_read_bytes_for_sequence,
)
from engine.inference.geometry import (
    attention_residual_scratch_bytes as attention_residual_scratch_bytes,
)
from engine.inference.geometry import kv_bytes_per_token as kv_bytes_per_token
from engine.inference.geometry import kv_cache_bytes_for_sequence as kv_cache_bytes_for_sequence
from engine.inference.geometry import linear_attention_state_bytes as linear_attention_state_bytes
from engine.inference.geometry import per_replica_kv_cache_bytes as per_replica_kv_cache_bytes
from engine.inference.geometry import (
    per_replica_recurrent_state_bytes as per_replica_recurrent_state_bytes,
)
from engine.inference.geometry import (
    per_replica_token_kv_cache_bytes as per_replica_token_kv_cache_bytes,
)
from engine.inference.geometry import (
    per_replica_token_kv_read_bytes as per_replica_token_kv_read_bytes,
)
from engine.inference.geometry import (
    per_tp_linear_attention_state_bytes as per_tp_linear_attention_state_bytes,
)
from engine.inference.geometry import prefill_parameter_tokens as prefill_parameter_tokens
from engine.inference.memory import compute_memory as compute_memory
from engine.inference.memory import draft_cache_bytes as draft_cache_bytes
from engine.inference.memory import draft_flops as draft_flops
from engine.inference.memory import peak_stage_weight_bytes as peak_stage_weight_bytes
from engine.inference.memory import per_gpu_weight_budget as per_gpu_weight_budget
from engine.inference.memory import profiled_non_kv_bytes as profiled_non_kv_bytes
from engine.inference.memory import resident_weights_per_gpu as resident_weights_per_gpu
from engine.inference.overheads import _active_weight_bytes as _active_weight_bytes
from engine.inference.overheads import _moe_tail_multiplier as _moe_tail_multiplier
from engine.inference.overheads import _paged_kv_pressure as _paged_kv_pressure
from engine.inference.overheads import decode_paged_oh as decode_paged_oh
from engine.inference.overheads import effective_prefill_length as effective_prefill_length
from engine.inference.overheads import fixed_paged_oh as fixed_paged_oh
from engine.inference.parallelism import factor_triples as factor_triples
from engine.inference.parallelism import factors as factors
from engine.inference.parallelism import kv_duplication_groups as kv_duplication_groups
from engine.inference.parallelism import (
    kv_duplication_groups_for_heads as kv_duplication_groups_for_heads,
)
from engine.inference.parallelism import kv_shards as kv_shards
from engine.inference.parallelism import kv_shards_for_heads as kv_shards_for_heads
from engine.inference.parallelism import strategy_label as strategy_label
from engine.inference.parallelism import tp_supported as tp_supported
from engine.inference.prefill import compute_prefill as compute_prefill
from engine.inference.processing import DataPhases as DataPhases
from engine.inference.processing import _data_phases as _data_phases
from engine.inference.processing import compute_data as compute_data
from engine.inference.processing import compute_data_capacity as compute_data_capacity
from engine.inference.processing import compute_user_experience as compute_user_experience
from engine.inference.results import CommBreakdown as CommBreakdown
from engine.inference.results import DataResult as DataResult
from engine.inference.results import DecodeResult as DecodeResult
from engine.inference.results import DeploymentPeakResult as DeploymentPeakResult
from engine.inference.results import EmbeddingDocStats as EmbeddingDocStats
from engine.inference.results import EmbeddingResult as EmbeddingResult
from engine.inference.results import MemoryResult as MemoryResult
from engine.inference.results import PrefillResult as PrefillResult
from engine.inference.results import RealtimeCapacityResult as RealtimeCapacityResult
from engine.inference.results import UserExperienceResult as UserExperienceResult
from engine.inference.runtime import spec_optimization_for as spec_optimization_for
from engine.inference.runtime import spec_runtime_for as spec_runtime_for
from engine.inference.speculation import SpecOptimization as SpecOptimization
from engine.inference.speculation import SpecRuntime as SpecRuntime
from engine.inference.speculation import resolve_spec_runtime as resolve_spec_runtime
from engine.inference.speculation import spec_acceptance_len as spec_acceptance_len
from engine.inference.speculation import spec_finite_output_tau as spec_finite_output_tau
from engine.inference.speculation import spec_prefix_survival as spec_prefix_survival
from engine.inference.speech import SpeechChunkWork as SpeechChunkWork
from engine.inference.speech import _compute_speech_chunk_capacity as _compute_speech_chunk_capacity
from engine.inference.speech import compute_realtime_capacity as compute_realtime_capacity
from engine.inference.speech import compute_realtime_max_users as compute_realtime_max_users
from engine.inference.speech import speech_chunk_work as speech_chunk_work
from engine.inference.strategies import default_strategy as default_strategy
from engine.inference.strategies import valid_strategies as valid_strategies
from engine.inference.sweeps import batch_axis_sweep as _batch_axis_sweep
from engine.inference.sweeps import embedding_doc_dist_for_state as _embedding_doc_dist_for_state
from engine.inference.sweeps import get_decode_bs as get_decode_bs
from engine.inference.sweeps import get_processing_pareto_bs as get_processing_pareto_bs
from engine.inference.sweeps import get_realtime_bs as get_realtime_bs
from engine.inference.sweeps import is_decode_pareto_model as _is_decode_pareto_model
from engine.inference.sweeps import iter_resolved_models as _iter_resolved_models

__all__ = [
    "BATCH_AXIS_HEADROOM",
    "CommBreakdown",
    "DATA_BATCH_SIZES",
    "DataPhases",
    "DataResult",
    "DecisionResult",
    "DecodeResult",
    "DeploymentPeakResult",
    "EMBEDDING_BATCH_SIZES",
    "EfficiencyParams",
    "EmbeddingDocStats",
    "EmbeddingResult",
    "ExecutionResolution",
    "GPU_POWER_UTILIZATION",
    "LATENT_UNLOCK_STEEPNESS",
    "LONG_CTX_DCP_SEQ",
    "MARGINAL_RECOMMENDATION_LIMIT",
    "MAX_REALTIME_USERS",
    "MemoryResult",
    "NIGHT_HOURS",
    "PROCESSING_PARETO_COLORS",
    "PrefillResult",
    "REALTIME_USER_SWEEP",
    "RealtimeCapacityResult",
    "SPEC_AUTO_K_PROBE_CONCURRENCY",
    "SPEC_DRAFT_LAUNCH_OVERHEAD_S",
    "SPEC_MIN_BENEFICIAL_SPEEDUP",
    "SPEC_REJECTION_SYNC_OVERHEAD_S",
    "SPEC_SCHEDULER_OVERHEAD_S",
    "SpecOptimization",
    "SpecRuntime",
    "SpeechChunkWork",
    "UNBOUNDED_BATCH",
    "USER_EXP_SWEEP",
    "UserExperienceResult",
    "_KV_BYTES_CACHE",
    "_KV_ELEMS_CACHE",
    "_LINEAR_STATE_CACHE",
    "_PP_PEAK_CACHE",
    "_REPLICA_KV_CACHE",
    "_REPLICA_KV_CACHE_MAX",
    "_active_weight_bytes",
    "_aligned_dist",
    "_attention_compression_ratios",
    "_attention_row_flops_per_head",
    "_batch_axis_sweep",
    "_causal_attention_pairs",
    "_compressed_attention_context_sum",
    "_compressed_attention_main_read_rows",
    "_compressed_attention_rows",
    "_compressed_indexer_cache_bytes",
    "_compute_decode_core",
    "_compute_speech_chunk_capacity",
    "_data_phases",
    "_decode_attention_work",
    "_decode_step_time",
    "_dense_tp_oh",
    "_eff_collective_bw",
    "_embedding_doc_dist_for_state",
    "_embedding_percentile",
    "_embedding_weighted_sequences",
    "_head_aligned_tp_shards",
    "_is_decode_pareto_model",
    "_iter_resolved_models",
    "_kv_bytes_per_layer",
    "_kv_elems_per_layer",
    "_kv_elems_per_layer_uncached",
    "_kv_heads_for_layer",
    "_kv_projection_count",
    "_linear_attention_work",
    "_local_context_tokens",
    "_moe_tail_multiplier",
    "_paged_kv_pressure",
    "_peak_layer_work",
    "_per_replica_kv_cache_bytes_uncached",
    "_per_tp_linear_attention_state_bytes_uncached",
    "_pp_boundary_counts",
    "_pp_boundary_oh",
    "_pp_bubble_multiplier",
    "_pp_peak_fraction",
    "_prefill_attention_work",
    "_realtime_audio_encoder_work",
    "_shared_sparse_attention_work",
    "_shared_sparse_global_cache_bytes",
    "_shared_sparse_index_rows",
    "_shared_sparse_local_cache_bytes",
    "_sparse_attention_context",
    "_sparse_indexer_work",
    "_split_attention_layers",
    "attention_kv_read_bytes_for_sequence",
    "attention_residual_scratch_bytes",
    "avg_dist",
    "communication_breakdown",
    "compute_data",
    "compute_data_capacity",
    "compute_decision",
    "compute_decode",
    "compute_decode_capacity",
    "compute_embedding",
    "compute_embedding_distribution",
    "compute_memory",
    "compute_prefill",
    "compute_realtime_capacity",
    "compute_realtime_max_users",
    "compute_user_experience",
    "context_supported",
    "decode_paged_oh",
    "default_strategy",
    "dist_percentile",
    "dist_share_leq",
    "dist_stats",
    "draft_cache_bytes",
    "draft_flops",
    "effective_prefill_length",
    "embedding_doc_stats",
    "embedding_output_bytes_per_input",
    "embedding_scratch_bytes_per_input",
    "embedding_sequence_length",
    "embedding_vectors_per_input",
    "factor_triples",
    "factors",
    "fixed_paged_oh",
    "get_decode_bs",
    "get_processing_pareto_bs",
    "get_realtime_bs",
    "gpu_flops",
    "gpu_supports_mxfp4",
    "gpu_supports_nvfp4",
    "kv_bytes_per_token",
    "kv_cache_bytes_for_sequence",
    "kv_duplication_groups",
    "kv_duplication_groups_for_heads",
    "kv_shards",
    "kv_shards_for_heads",
    "linear_attention_state_bytes",
    "model_gpu_flops",
    "normalize_dist",
    "operator_compute_seconds",
    "optimize_spec_k",
    "peak_stage_weight_bytes",
    "per_gpu_weight_budget",
    "per_replica_kv_cache_bytes",
    "per_replica_recurrent_state_bytes",
    "per_replica_token_kv_cache_bytes",
    "per_replica_token_kv_read_bytes",
    "per_tp_linear_attention_state_bytes",
    "physical_placement",
    "prefill_parameter_tokens",
    "profiled_non_kv_bytes",
    "resident_weights_per_gpu",
    "resolve_execution",
    "resolve_spec_runtime",
    "spec_acceptance_len",
    "spec_finite_output_tau",
    "spec_optimization_for",
    "spec_prefix_survival",
    "spec_runtime_for",
    "speech_chunk_work",
    "strategy_label",
    "tp_supported",
    "valid_strategies",
]
