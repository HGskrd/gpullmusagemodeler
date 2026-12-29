"""Engine inference results."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MemoryResult:
    requested: float
    weights: float
    profiled_non_kv: float
    kv_reserved: float
    kv_budget: float
    kv_per_token: float
    # Loss of GPU cache space to host tables after applying both the
    # per-device and shared physical caps. Distinct from bytes per copy.
    shared_host_charge: float = 0.0

    @property
    def budgeted_weights(self) -> float:
        return self.weights + self.shared_host_charge


@dataclass
class DecodeResult:
    tps: int
    lat: float
    step_ms: float
    max_slots: int
    per_user_tps: float  # Unrounded slowest replica for speed-floor comparisons.
    spec_tau: float = 0.0  # tokens emitted per speculative cycle; 0 when spec is off
    spec_speedup: float = 1.0  # per-token latency ratio vs the same topology without spec


@dataclass
class PrefillResult:
    tps: int
    service_time: float
    rps: float
    max_batch: int


@dataclass
class DataResult:
    rps: float
    tps: int
    prefill_frac: float
    ttft_ms: float = 0.0
    step_ms: float = 0.0


@dataclass
class EmbeddingResult:
    rps: float
    tps: int
    vectors_per_second: float
    output_mb_s: float
    service_time: float
    max_batch: int
    seq_len: int
    vectors_per_input: float
    p50_seq_len: int = 0
    p90_seq_len: int = 0
    p99_seq_len: int = 0
    output_bytes_per_input: float = 0.0
    batch_interval: float = 0.0  # filled pipeline, distinct from isolated service time


@dataclass(frozen=True)
class EmbeddingDocStats:
    mean_seq_len: float
    p50_seq_len: int
    p90_seq_len: int
    p99_seq_len: int
    mean_vectors_per_input: float
    mean_output_bytes_per_input: float
    mean_scratch_bytes_per_input: float


@dataclass
class UserExperienceResult:
    arrival_rps: float
    decode_step_ms: float
    ttft_ms: float
    response_s: float
    inflight: float


@dataclass
class RealtimeCapacityResult:
    users: int
    realtime_factor: float
    per_user_tps: float
    total_tps: int
    step_ms: float
    max_slots: int
    required_tps: float
    chunk_latency_ms: float
    pipeline_interval_ms: float
    reference_streams: int = 0


@dataclass
class DeploymentPeakResult:
    tps: int
    rps: float
    batch_size: int
    prefill_frac: float


@dataclass
class CommBreakdown:
    dense_tp: float = 0.0
    pp_boundary: float = 0.0
    tp_cross_node: bool = False
    tp_cross_scale_up_domain: bool = False
    pp_cross_node_boundaries: int = 0
    ep_advisory: bool = False
    # Expert parallelism is not a planner topology dimension.  Keep this explicit
    # instead of silently charging TP as if it were EP; callers can disclose it.
    expert_parallel_unmodeled: bool = False
    dcp_advisory: bool = False

    @property
    def total(self) -> float:
        return self.dense_tp + self.pp_boundary
