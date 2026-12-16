"""Engine inference embedding."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    EMBEDDING_DOC_BUCKETS,
    GPU,
    Bucket,
    Model,
)
from domain.distributions import aligned_dist, normalize_dist
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _prefill_attention_work
from engine.inference.communication import communication_breakdown
from engine.inference.constants import UNBOUNDED_BATCH
from engine.inference.execution import operator_compute_seconds
from engine.inference.geometry import _pp_peak_fraction
from engine.inference.memory import compute_memory
from engine.inference.overheads import _active_weight_bytes, fixed_paged_oh
from engine.inference.results import EmbeddingDocStats, EmbeddingResult


def embedding_sequence_length(m: Model, requested_seq_len: int) -> int:
    profile = getattr(m, "embedding_profile", None)
    if profile is None:
        return 0
    max_len = max(int(profile.max_sequence_length or 0), 1)
    return max(1, min(max(int(requested_seq_len or 0), 1), max_len))


def embedding_vectors_per_input(m: Model, seq_len: int) -> int:
    profile = getattr(m, "embedding_profile", None)
    if profile is None:
        return 0
    if profile.contextual_chunk_tokens > 0:
        return max(1, math.ceil(seq_len / profile.contextual_chunk_tokens))
    if profile.supports_late_interaction:
        max_vectors = int(profile.document_length or profile.max_sequence_length or seq_len)
        token_vectors = max(1, min(max(int(seq_len), 1), max_vectors))
        return token_vectors + (1 if profile.supports_single_vector else 0)
    return 1


def embedding_output_bytes_per_input(m: Model, seq_len: int) -> float:
    profile = getattr(m, "embedding_profile", None)
    if profile is None:
        return 0.0
    vectors = embedding_vectors_per_input(m, seq_len)
    dim = (
        int(profile.late_interaction_dim or profile.output_dim)
        if profile.supports_late_interaction
        else int(profile.output_dim)
    )
    return vectors * max(dim, 1) * max(float(profile.vector_bytes_per_elem), 0.25)


def _embedding_weighted_sequences(
    m: Model,
    doc_dist: list[int],
    buckets: list[Bucket] = EMBEDDING_DOC_BUCKETS,
) -> list[tuple[float, int, Bucket]]:
    values = aligned_dist(doc_dist, buckets)
    weights = normalize_dist(values)
    return [
        (weights[i], embedding_sequence_length(m, bucket.length), bucket)
        for i, bucket in enumerate(buckets)
        if weights[i] > 0
    ]


def _embedding_percentile(weighted_sequences: list[tuple[float, int, Bucket]], pct: float) -> int:
    pct = min(max(pct, 0.0), 1.0)
    cdf = 0.0
    for share, seq_len, _bucket in weighted_sequences:
        cdf += share
        if pct <= cdf + 1e-9:
            return seq_len
    return weighted_sequences[-1][1] if weighted_sequences else 0


def embedding_doc_stats(
    m: Model,
    doc_dist: list[int],
    buckets: list[Bucket] = EMBEDDING_DOC_BUCKETS,
    prec: str = "bf16",
) -> EmbeddingDocStats:
    weighted = _embedding_weighted_sequences(m, doc_dist, buckets)
    if not weighted:
        return EmbeddingDocStats(0.0, 0, 0, 0, 0.0, 0.0, 0.0)

    mean_seq = sum(share * seq for share, seq, _bucket in weighted)
    mean_vectors = sum(
        share * embedding_vectors_per_input(m, seq) for share, seq, _bucket in weighted
    )
    mean_output = sum(
        share * embedding_output_bytes_per_input(m, seq) for share, seq, _bucket in weighted
    )
    mean_scratch = sum(
        share * embedding_scratch_bytes_per_input(m, seq, prec) for share, seq, _bucket in weighted
    )
    return EmbeddingDocStats(
        mean_seq_len=mean_seq,
        p50_seq_len=_embedding_percentile(weighted, 0.50),
        p90_seq_len=_embedding_percentile(weighted, 0.90),
        p99_seq_len=_embedding_percentile(weighted, 0.99),
        mean_vectors_per_input=mean_vectors,
        mean_output_bytes_per_input=mean_output,
        mean_scratch_bytes_per_input=mean_scratch,
    )


def embedding_scratch_bytes_per_input(m: Model, seq_len: int, prec: str) -> float:
    """Approximate inference scratch for one encoder item.

    Embedding inference does not reserve decode KV slots. The remaining memory after
    weights is instead used as a batch-sized activation/output work buffer. Flash attention
    keeps the attention side close to linear memory, so this intentionally models a compact
    forward buffer instead of training-style saved activations.
    """
    hidden = max(m.hidden_size, m.attention_query_head_count * max(m.head_dim, 1), 1)
    bpe = m.kv_cache_bytes_per_elem(prec)
    activation = seq_len * hidden * bpe * 4.0
    return activation + embedding_output_bytes_per_input(m, seq_len)


def compute_embedding(
    m: Model,
    strat: tuple[int, int, int],
    bs: int,
    seq_len: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
) -> Optional[EmbeddingResult]:
    profile = m.embedding_profile
    if profile is None:
        return None
    if profile.contextual_chunk_tokens > 0 and seq_len > profile.max_sequence_length:
        return None

    tp, pp, dp = strat
    seq = embedding_sequence_length(m, seq_len)
    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff)
    if mem is None:
        return None

    pr = math.ceil(bs / max(dp, 1))
    scratch_per = embedding_scratch_bytes_per_input(m, seq, prec)
    max_per_replica = int(mem.kv_budget / scratch_per) if scratch_per > 0 else UNBOUNDED_BATCH
    if pr > max_per_replica:
        return None

    pp_fraction = _pp_peak_fraction(m, pp)
    ffn = 2 * m.active_params * pr * seq * pp_fraction
    att = _prefill_attention_work(
        m, pr, seq, pp, causal=bool(m.embedding_profile and m.embedding_profile.causal_attention)
    )
    ct = operator_compute_seconds(g, m, prec, ffn, att, "prefill") / (max(tp, 1) * eff.comp_eff)

    aw = _active_weight_bytes(m, prec)
    mt = (aw * pp_fraction / max(tp, 1)) / (g.effective_bw * eff.bw_eff)
    output_time = (embedding_output_bytes_per_input(m, seq) * pr) / (g.effective_bw * eff.bw_eff)
    comm = communication_breakdown(m, tp, pp, pr * seq, seq, g, eff)

    t = (max(ct, mt) + output_time + comm.total) * (
        1 + eff.overhead * 1.2 + fixed_paged_oh(seq, eff, 0.20)
    )
    if t <= 0:
        return None

    rps = bs / t
    vectors_per_input = embedding_vectors_per_input(m, seq)
    output_bytes = embedding_output_bytes_per_input(m, seq)
    output_bps = rps * output_bytes
    return EmbeddingResult(
        rps=round(rps * 100) / 100,
        tps=round(rps * seq),
        vectors_per_second=round(rps * vectors_per_input),
        output_mb_s=round((output_bps / 1e6) * 100) / 100,
        service_time=t,
        max_batch=max_per_replica * max(dp, 1),
        seq_len=seq,
        vectors_per_input=vectors_per_input,
        p50_seq_len=seq,
        p90_seq_len=seq,
        p99_seq_len=seq,
        output_bytes_per_input=output_bytes,
    )


def compute_embedding_distribution(
    m: Model,
    strat: tuple[int, int, int],
    bs: int,
    doc_dist: list[int],
    buckets: list[Bucket],
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
) -> Optional[EmbeddingResult]:
    profile = m.embedding_profile
    if profile is None:
        return None
    if profile.contextual_chunk_tokens > 0 and any(
        weight > 0 and bucket.length > profile.max_sequence_length
        for weight, bucket in zip(doc_dist, buckets)
    ):
        return None

    tp, pp, dp = strat
    stats = embedding_doc_stats(m, doc_dist, buckets, prec)
    if stats.mean_seq_len <= 0:
        return None

    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff)
    if mem is None:
        return None

    pr = math.ceil(bs / max(dp, 1))
    max_per_replica = (
        int(mem.kv_budget / stats.mean_scratch_bytes_per_input)
        if stats.mean_scratch_bytes_per_input > 0
        else UNBOUNDED_BATCH
    )
    if pr > max_per_replica:
        return None

    pp_fraction = _pp_peak_fraction(m, pp)
    ffn = 2 * m.active_params * pr * stats.mean_seq_len * pp_fraction
    att = sum(
        share
        * _prefill_attention_work(
            m,
            pr,
            seq,
            pp,
            causal=bool(m.embedding_profile and m.embedding_profile.causal_attention),
        )
        for share, seq, _bucket in _embedding_weighted_sequences(m, doc_dist, buckets)
    )
    ct = operator_compute_seconds(g, m, prec, ffn, att, "prefill") / (max(tp, 1) * eff.comp_eff)

    aw = _active_weight_bytes(m, prec)
    mt = (aw * pp_fraction / max(tp, 1)) / (g.effective_bw * eff.bw_eff)
    output_time = (stats.mean_output_bytes_per_input * pr) / (g.effective_bw * eff.bw_eff)
    comm = communication_breakdown(m, tp, pp, pr * stats.mean_seq_len, stats.mean_seq_len, g, eff)

    t = (max(ct, mt) + output_time + comm.total) * (
        1 + eff.overhead * 1.2 + fixed_paged_oh(stats.mean_seq_len, eff, 0.20)
    )
    if t <= 0:
        return None

    rps = bs / t
    output_bps = rps * stats.mean_output_bytes_per_input
    return EmbeddingResult(
        rps=round(rps * 100) / 100,
        tps=round(rps * stats.mean_seq_len),
        vectors_per_second=round(rps * stats.mean_vectors_per_input),
        output_mb_s=round((output_bps / 1e6) * 100) / 100,
        service_time=t,
        max_batch=max_per_replica * max(dp, 1),
        seq_len=round(stats.mean_seq_len),
        vectors_per_input=stats.mean_vectors_per_input,
        p50_seq_len=stats.p50_seq_len,
        p90_seq_len=stats.p90_seq_len,
        p99_seq_len=stats.p99_seq_len,
        output_bytes_per_input=stats.mean_output_bytes_per_input,
    )
