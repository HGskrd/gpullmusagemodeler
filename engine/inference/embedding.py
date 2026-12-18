"""Engine inference embedding."""

from __future__ import annotations

import math

from data import EMBEDDING_DOC_BUCKETS, GPU, Bucket, Model
from domain.distributions import aligned_dist, normalize_dist
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _prefill_attention_work
from engine.inference.forward import forward_scratch_bytes, forward_timing
from engine.inference.memory import compute_memory
from engine.inference.results import EmbeddingDocStats, EmbeddingResult


def embedding_length_options(state) -> dict[str, bool]:
    """Only explicit presets override document defaults, including after import."""
    preset = getattr(state, "embedding_doc_pre", "")
    return {"query": preset == "Query", "extended_context": preset == "Extended"}


def embedding_sequence_length(
    m: Model, requested_seq_len: int, *, extended_context: bool = False, query: bool = False
) -> int:
    """Apply the wrapper default unless the caller explicitly extends documents."""
    profile = m.embedding_profile
    if profile is None:
        return 0
    limit = profile.input_limit(query=query, extended_context=extended_context)
    return max(1, min(int(requested_seq_len or 0), limit))


def embedding_vectors_per_input(
    m: Model, seq_len: int, *, extended_context: bool = False, masked_tokens: int = 0
) -> int:
    """Use retained token counts when known, otherwise report an upper bound."""
    profile = m.embedding_profile
    if profile is None:
        return 0
    seq = embedding_sequence_length(m, seq_len, extended_context=extended_context)
    if profile.contextual_chunk_tokens > 0:
        return max(1, math.ceil(seq / profile.contextual_chunk_tokens))
    if profile.supports_late_interaction:
        retained = max(0, seq - max(0, masked_tokens))
        return retained + int(profile.supports_single_vector)
    return 1


def embedding_output_bytes_per_input(
    m: Model, seq_len: int, *, extended_context: bool = False, masked_tokens: int = 0
) -> float:
    profile = m.embedding_profile
    if profile is None:
        return 0.0
    vectors = embedding_vectors_per_input(
        m, seq_len, extended_context=extended_context, masked_tokens=masked_tokens
    )
    dim = (
        int(profile.late_interaction_dim or profile.output_dim)
        if profile.supports_late_interaction
        else int(profile.output_dim)
    )
    return vectors * max(dim, 1) * max(float(profile.vector_bytes_per_elem), 0.25)


def embedding_scratch_bytes_per_input(
    m: Model, seq_len: int, prec: str, *, extended_context: bool = False, masked_tokens: int = 0
) -> float:
    """Forward scratch and output bytes. Weight and KV formats do not set activations."""
    seq = embedding_sequence_length(m, seq_len, extended_context=extended_context)
    scratch = forward_scratch_bytes(m, seq)
    if m.embedding_profile and m.embedding_profile.eager_attention:
        # A single eager layer can hold BF16 logits plus FP32 softmax input
        # and output. Conservative unsharded proxy, not training activations.
        scratch += (2 + 4 + 4) * m.attention_query_head_count * seq**2
    return scratch + embedding_output_bytes_per_input(
        m, seq, extended_context=extended_context, masked_tokens=masked_tokens
    )


def _embedding_weighted_sequences(
    m: Model, doc_dist: list[int], buckets: list[Bucket], extended_context: bool, query: bool
) -> list[tuple[float, int]]:
    weights = normalize_dist(aligned_dist(doc_dist, buckets))
    return [
        (
            share,
            embedding_sequence_length(
                m, bucket.length, extended_context=extended_context, query=query
            ),
        )
        for share, bucket in zip(weights, buckets)
        if share > 0
    ]


def _embedding_percentile(weighted: list[tuple[float, int]], pct: float) -> int:
    cdf = 0.0
    for share, seq_len in weighted:
        cdf += share
        if pct <= cdf + 1e-9:
            return seq_len
    return weighted[-1][1] if weighted else 0


def _stats(
    m: Model,
    weighted: list[tuple[float, int]],
    prec: str,
    extended_context: bool,
    masked_tokens: int,
) -> EmbeddingDocStats:
    mean_vectors = mean_output = mean_scratch = 0.0
    for share, seq in weighted:
        mean_vectors += share * embedding_vectors_per_input(
            m, seq, extended_context=extended_context, masked_tokens=masked_tokens
        )
        mean_output += share * embedding_output_bytes_per_input(
            m, seq, extended_context=extended_context, masked_tokens=masked_tokens
        )
        mean_scratch += share * embedding_scratch_bytes_per_input(
            m, seq, prec, extended_context=extended_context, masked_tokens=masked_tokens
        )
    return EmbeddingDocStats(
        mean_seq_len=sum(share * seq for share, seq in weighted),
        p50_seq_len=_embedding_percentile(weighted, 0.50),
        p90_seq_len=_embedding_percentile(weighted, 0.90),
        p99_seq_len=_embedding_percentile(weighted, 0.99),
        mean_vectors_per_input=mean_vectors,
        mean_output_bytes_per_input=mean_output,
        mean_scratch_bytes_per_input=mean_scratch,
    )


def embedding_doc_stats(
    m: Model,
    doc_dist: list[int],
    buckets: list[Bucket] = EMBEDDING_DOC_BUCKETS,
    prec: str = "bf16",
    *,
    extended_context: bool = False,
    query: bool = False,
) -> EmbeddingDocStats:
    weighted = _embedding_weighted_sequences(m, doc_dist, buckets, extended_context, query)
    return _stats(m, weighted, prec, extended_context, 0)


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
    *,
    extended_context: bool = False,
    query: bool = False,
    masked_tokens: int = 0,
) -> EmbeddingResult | None:
    profile = m.embedding_profile
    if profile is None:
        return None
    if profile.contextual_chunk_tokens > 0 and seq_len > profile.max_sequence_length:
        return None
    seq = embedding_sequence_length(m, seq_len, extended_context=extended_context, query=query)
    return _compute_embedding(
        m,
        strat,
        bs,
        [(1.0, seq)],
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        eff,
        extended_context,
        masked_tokens,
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
    *,
    extended_context: bool = False,
    query: bool = False,
) -> EmbeddingResult | None:
    profile = m.embedding_profile
    if profile is None:
        return None
    if profile.contextual_chunk_tokens > 0 and any(
        weight > 0 and bucket.length > profile.max_sequence_length
        for weight, bucket in zip(aligned_dist(doc_dist, buckets), buckets)
    ):
        return None
    weighted = _embedding_weighted_sequences(m, doc_dist, buckets, extended_context, query)
    return _compute_embedding(
        m, strat, bs, weighted, g, mu, profiled_non_kv_gb, prec, eff, extended_context, 0
    )


def _compute_embedding(
    m: Model,
    strat: tuple[int, int, int],
    bs: int,
    weighted: list[tuple[float, int]],
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
    extended_context: bool,
    masked_tokens: int,
) -> EmbeddingResult | None:
    profile = m.embedding_profile
    tp, pp, dp = strat
    if not profile or not weighted or min(bs, tp, pp, dp) < 1:
        return None
    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff)
    if mem is None:
        return None

    stats = _stats(m, weighted, prec, extended_context, masked_tokens)
    scratch = stats.mean_scratch_bytes_per_input
    work_length = stats.mean_seq_len
    # A packed batch uses mean scratch, but each document still has to
    # fit by itself. A rare long input must not disappear into the mean.
    longest = max(seq for _, seq in weighted)
    peak = embedding_scratch_bytes_per_input(
        m, longest, prec, extended_context=extended_context, masked_tokens=masked_tokens
    )
    if peak > mem.kv_budget:
        return None
    if profile.eager_attention:
        # Eager batches pad to the longest input. A rare long bucket must fit
        # even when its share would disappear into a small average allocation.
        scratch = peak
        if bs > dp:
            # Charge padded matrix work while reporting only useful input tokens.
            weighted = [(1.0, longest)]
            work_length = longest
    max_per_replica = int(mem.kv_budget / scratch)
    pr = math.ceil(bs / dp)
    if pr > max_per_replica:
        return None

    attention = sum(
        share * _prefill_attention_work(m, pr, seq, 1, causal=profile.causal_attention)
        for share, seq in weighted
    )
    timing = forward_timing(
        m,
        tp,
        pp,
        pr,
        work_length,
        g,
        prec,
        eff,
        attention_flops=attention,
        output_bytes=stats.mean_output_bytes_per_input,
    )
    if not math.isfinite(timing.interval) or timing.interval <= 0:
        return None
    rps = bs / timing.interval
    return EmbeddingResult(
        rps=rps,
        tps=round(rps * stats.mean_seq_len),
        vectors_per_second=rps * stats.mean_vectors_per_input,
        output_mb_s=rps * stats.mean_output_bytes_per_input / 1e6,
        service_time=timing.service_time,
        batch_interval=timing.interval,
        max_batch=max_per_replica * dp,
        seq_len=round(stats.mean_seq_len),
        vectors_per_input=stats.mean_vectors_per_input,
        p50_seq_len=stats.p50_seq_len,
        p90_seq_len=stats.p90_seq_len,
        p99_seq_len=stats.p99_seq_len,
        output_bytes_per_input=stats.mean_output_bytes_per_input,
    )
