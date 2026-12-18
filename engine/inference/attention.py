"""Engine inference attention."""

from __future__ import annotations

import math

from data import (
    Model,
)
from data.text_geometry import INDEX_TAIL_BYTES_PER_SLOT, LAYER_PATTERNS
from engine.inference.geometry import (
    _attention_compression_ratios,
    _attention_row_flops_per_head,
    _compressed_attention_main_read_rows,
    _local_context_tokens,
    _pp_peak_fraction,
    _shared_sparse_attention_work,
    _split_attention_layers,
    sparse_gather_rows,
    sparse_index_rows,
)


def context_supported(m: Model, input_tokens: float, output_tokens: float = 0.0) -> bool:
    limit = max(int(getattr(m, "max_context_tokens", 0) or 0), 1)
    return (
        (not m.max_input_tokens or input_tokens <= m.max_input_tokens)
        and (not m.max_output_tokens or output_tokens <= m.max_output_tokens)
        and max(float(input_tokens), 0.0) + max(float(output_tokens), 0.0) <= limit
    )


def _linear_attention_work(m: Model, seq_len: float) -> float:
    layers = m.linear_attention_layer_count
    if layers <= 0:
        return 0.0
    heads = m.linear_attention_head_count
    head_dim = m.linear_attention_head_size
    if m.linear_attention_delta_steps:
        # GDP performs a matrix-vector product and a rank-one update per
        # delta step, then one query readout. Callers count two FLOPs per MAC.
        passes = 2 * m.linear_attention_delta_steps + 1
        return (
            layers * heads * head_dim * m.linear_attention_k_head_size * passes * max(seq_len, 0.0)
        )
    return layers * heads * head_dim * m.linear_attention_state_width * max(seq_len, 0.0)


def _compressed_attention_context_sum(m: Model, seq_len: float) -> float:
    """Sum the main-attention context rows across compressed target layers."""
    return sum(
        _compressed_attention_main_read_rows(m, seq_len, ratio)
        for ratio in _attention_compression_ratios(m)
    )


def _sparse_indexer_work(m: Model, pr: int, seq_len: float, *, prefill: bool) -> float:
    """Closed-form DSA indexer work under the estimator's attention conventions.

    The lightweight indexer performs one QK-style dot product over the available
    context. During prefill all query positions run that scan; decode has one scan
    per active sequence. IndexShare is represented by the explicit number of
    layers that evaluate an indexer, with other layers reusing their selected KV
    positions.
    """
    heads = max(int(m.sparse_indexer_heads), 0)
    head_dim = max(int(m.sparse_indexer_head_dim), 0)
    layers = max(int(m.sparse_indexer_layers), 0)
    if layers <= 0 or heads <= 0 or head_dim <= 0:
        return 0.0
    seq = max(seq_len, 0.0)
    query_positions = seq if prefill else 1.0
    if m.hybrid_moe and prefill:
        # Sparse MQA indexes causal keys, including the current position.
        query_positions = (seq + 1) / 2
    ratios = _attention_compression_ratios(m)
    indexer_ratio = max(int(m.compressed_attention_indexer_ratio), 0)
    if ratios and indexer_ratio > 0:
        indexed_layers = sum(1 for ratio in ratios if ratio == indexer_ratio)
        indexed_context = math.floor(seq / indexer_ratio)
        scan_work = float(indexed_layers * indexed_context)
    else:
        scan_work = layers * sparse_index_rows(m, seq)
    # One QK matmul at two FLOPs per multiply-add.
    return 2 * pr * heads * head_dim * query_positions * scan_work


def _dense_layers(m: Model) -> int:
    """Full-attention exceptions in an otherwise sparse global stack."""
    return LAYER_PATTERNS.get(m.key, "").count("F") if m.sparse_attention_top_k else 0


def _index_replication(m: Model, tp: int) -> float:
    # Callers divide aggregate work by TP. Pinned vLLM index projections
    # are replicated except MiniMax M3 (nvidia/model.py:890-895), which
    # splits queries up to the number of available index heads.
    if m.key in {"minimax3", "minimax-m3.1-flash"}:
        return tp / max(1, min(tp, m.sparse_indexer_heads))
    return float(tp)


def _decode_attention_work(m: Model, pr: int, avg_seq: float, pp: int, *, tp: int = 1) -> float:
    if m.shared_sparse_attention is not None:
        return _shared_sparse_attention_work(m, pr, avg_seq, pp, prefill=False, tp=tp)
    compressed_context = _compressed_attention_context_sum(m, avg_seq)
    if compressed_context > 0:
        main_work = m.attention_query_head_count * _attention_row_flops_per_head(m)
        dot_product_work = pr * main_work * compressed_context
        indexer_work = _sparse_indexer_work(m, pr, avg_seq, prefill=False) * _index_replication(
            m, tp
        )
        return (dot_product_work + indexer_work) * _pp_peak_fraction(m, pp)

    full_layers, local_layers = _split_attention_layers(
        m.attention_layer_count, m.local_attention_layers
    )
    full_row = m.attention_query_head_count * _attention_row_flops_per_head(m)
    local_row = (
        2.0
        * m.local_attention_head_count
        * (
            m.local_attention_head_size
            + (m.attention_value_head_dim or m.local_attention_head_size)
        )
    )
    dense = _dense_layers(m)
    full_work = full_row * (
        dense * avg_seq + (full_layers - dense) * sparse_gather_rows(m, avg_seq)
    )
    local_work = local_layers * local_row * _local_context_tokens(m, avg_seq)
    linear_work = _linear_attention_work(m, 1.0)
    # QK and AV are each one matrix multiply (2 FLOPs per multiply-add).
    dot_product_work = pr * (full_work + local_work)
    indexer_work = _sparse_indexer_work(m, pr, avg_seq, prefill=False) * _index_replication(m, tp)
    recurrent_work = 2 * pr * linear_work
    return (dot_product_work + indexer_work + recurrent_work) * _pp_peak_fraction(m, pp)


def _realtime_audio_encoder_work(profile, pr: int, pp: int) -> float:
    audio_params = max(float(getattr(profile, "audio_encoder_params", 0.0)), 0.0)
    audio_tokens = max(int(getattr(profile, "audio_tokens_per_step", 1)), 1)
    pp = max(pp, 1)

    # The normal decoder step already accounts for one full model pass. Voxtral
    # realtime expands every streaming text tick into several causal audio
    # encoder tokens, so add only those extra encoder-token passes here.
    extra_token_passes = max(audio_tokens - 1, 0)
    ffn_work = 2 * audio_params * extra_token_passes * pr / pp

    layers = max(int(getattr(profile, "audio_attention_layers", 0)), 0)
    heads = max(int(getattr(profile, "audio_attention_heads", 0)), 0)
    head_dim = max(int(getattr(profile, "audio_attention_head_dim", 0)), 0)
    window = max(int(getattr(profile, "audio_attention_window", 0)), audio_tokens)
    attention_work = 4 * pr * layers * heads * head_dim * audio_tokens * window / pp
    return ffn_work + attention_work


def _causal_attention_pairs(seq_len: float, window: float) -> float:
    """Key positions summed over causal queries: sum_p min(p + 1, window).

    A decoder prompt attends only to positions at or before each query, so its
    prefill attention rectangle is a triangle: seq*(seq+1)/2 pairs at full
    window, and seq*window - window*(window-1)/2 once the window is shorter
    than the prompt.
    """
    seq = max(float(seq_len), 0.0)
    window = max(float(window), 0.0)
    if window <= 0 or window >= seq:
        return seq * (seq + 1) / 2.0
    return seq * window - window * (window - 1) / 2.0


def _gather_pairs(m: Model, seq: float) -> float:
    """Sum per-query sparse gathers, including each partial index group."""
    top_k = m.sparse_attention_top_k
    base = _causal_attention_pairs(seq, top_k)
    if m.key not in INDEX_TAIL_BYTES_PER_SLOT or seq <= top_k:
        return base
    # Above top-k, the open group adds a repeating 1, 2, ..., r-1, 0
    # suffix. Hy4 Flash instead reserves a full group inside top-k.
    ratio = m.sparse_indexer_compression_ratio
    groups, tail = divmod(seq - top_k, ratio)
    if m.key == "hy4-flash":
        return base - (groups * ratio * (ratio - 1) + tail * (2 * ratio - tail - 1)) / 2
    return base + (groups * ratio * (ratio - 1) + tail * (tail + 1)) / 2


def _prefill_attention_work(
    m: Model,
    pr: int,
    seq_len: int,
    pp: int,
    causal: bool = True,
    *,
    cached_tokens: int = 0,
    tp: int = 1,
) -> float:
    """Charge fresh queries only, with keys visible across the entire prompt."""
    seq = max(float(seq_len), 0.0)
    prefix = max(cached_tokens, 0) if causal else 0
    visible = prefix + seq
    if not seq:
        return 0.0
    if m.shared_sparse_attention is not None:
        return _shared_sparse_attention_work(
            m, pr, visible, pp, prefill=True, query_tokens=seq, tp=tp
        )
    # Index scans use a final-length rectangle except for causal sparse MQA.
    # Subtracting two rectangles would also charge old queries for new keys.
    indexer_work = _sparse_indexer_work(m, pr, visible, prefill=True)
    if prefix:
        if m.hybrid_moe:
            indexer_work -= _sparse_indexer_work(m, pr, prefix, prefill=True)
        else:
            indexer_work *= seq / visible
    indexer_work *= _index_replication(m, tp)
    compressed_context = _compressed_attention_context_sum(m, visible)
    if compressed_context > 0:
        # Closed-form upper bound: charge every prompt query the final prompt's
        # compressed context rather than simulating each compression boundary.
        main_work = (
            m.attention_query_head_count
            * _attention_row_flops_per_head(m)
            * seq
            * compressed_context
        )
        dot_product_work = pr * main_work
        return (dot_product_work + indexer_work) * _pp_peak_fraction(m, pp)

    full_layers, local_layers = _split_attention_layers(
        m.attention_layer_count, m.local_attention_layers
    )
    full_qk_dim = m.global_head_dim or m.head_dim
    full_width = (
        m.attention_query_head_count
        * (full_qk_dim + (m.attention_value_head_dim or full_qk_dim))
        / 2.0
    )
    local_width = (
        m.local_attention_head_count
        * (
            m.local_attention_head_size
            + (m.attention_value_head_dim or m.local_attention_head_size)
        )
        / 2.0
    )
    if causal:
        # Decoder prefill is causal: QK^T and AV each cost half the rectangle.
        # Top-k sparse selection and sliding windows keep the same bound shape
        # because early queries cannot select or see more than precede them.
        local_window = _local_context_tokens(m, visible)
        full_pairs = _gather_pairs(m, visible)
        dense_pairs = seq * (visible + prefix + 1) / 2
        local_pairs = _causal_attention_pairs(visible, local_window)
        if prefix:
            full_pairs -= _gather_pairs(m, prefix)
            local_pairs -= _causal_attention_pairs(prefix, local_window)
    else:
        # Bidirectional encoders (embedding models) attend the full rectangle.
        full_pairs = seq * sparse_gather_rows(m, seq)
        dense_pairs = seq * seq
        local_pairs = seq * _local_context_tokens(m, seq)
    dense = _dense_layers(m)
    full_work = full_width * (dense * dense_pairs + (full_layers - dense) * full_pairs)
    local_work = local_layers * local_width * local_pairs
    linear_work = _linear_attention_work(m, seq)
    dot_product_work = 4 * pr * (full_work + local_work)
    recurrent_work = 2 * pr * linear_work
    return (dot_product_work + indexer_work + recurrent_work) * _pp_peak_fraction(m, pp)
