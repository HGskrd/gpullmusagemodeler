"""Engine inference attention."""

from __future__ import annotations

import math

from data import (
    Model,
)
from engine.inference.geometry import (
    _attention_compression_ratios,
    _attention_row_flops_per_head,
    _compressed_attention_main_read_rows,
    _local_context_tokens,
    _pp_peak_fraction,
    _shared_sparse_attention_work,
    _sparse_attention_context,
    _split_attention_layers,
)


def context_supported(m: Model, input_tokens: float, output_tokens: float = 0.0) -> bool:
    limit = max(int(getattr(m, "max_context_tokens", 0) or 0), 1)
    return max(float(input_tokens), 0.0) + max(float(output_tokens), 0.0) <= limit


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
    return layers * heads * head_dim * head_dim * max(seq_len, 0.0)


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
    elif m.sparse_indexer_compression_ratio > 0:
        indexed_context = math.ceil(seq / m.sparse_indexer_compression_ratio)
        scan_work = float(layers * indexed_context)
    else:
        scan_work = layers * seq
    # One QK matmul at two FLOPs per multiply-add.
    return 2 * pr * heads * head_dim * query_positions * scan_work


def _decode_attention_work(m: Model, pr: int, avg_seq: float, pp: int) -> float:
    if m.shared_sparse_attention is not None:
        return _shared_sparse_attention_work(m, pr, avg_seq, pp, prefill=False)
    compressed_context = _compressed_attention_context_sum(m, avg_seq)
    if compressed_context > 0:
        main_work = m.attention_query_head_count * _attention_row_flops_per_head(m)
        dot_product_work = pr * main_work * compressed_context
        indexer_work = _sparse_indexer_work(m, pr, avg_seq, prefill=False)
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
    full_work = full_layers * full_row * _sparse_attention_context(m, avg_seq)
    local_work = local_layers * local_row * _local_context_tokens(m, avg_seq)
    linear_work = _linear_attention_work(m, 1.0)
    # QK and AV are each one matrix multiply (2 FLOPs per multiply-add).
    dot_product_work = pr * (full_work + local_work)
    indexer_work = _sparse_indexer_work(m, pr, avg_seq, prefill=False)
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


def _prefill_attention_work(m: Model, pr: int, seq_len: int, pp: int, causal: bool = True) -> float:
    seq = max(float(seq_len), 0.0)
    if m.shared_sparse_attention is not None:
        return _shared_sparse_attention_work(m, pr, seq, pp, prefill=True)
    compressed_context = _compressed_attention_context_sum(m, seq)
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
        indexer_work = _sparse_indexer_work(m, pr, seq, prefill=True)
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
        full_pairs = _causal_attention_pairs(seq, _sparse_attention_context(m, seq))
        local_pairs = _causal_attention_pairs(seq, _local_context_tokens(m, seq))
    else:
        # Bidirectional encoders (embedding models) attend the full rectangle.
        full_pairs = seq * _sparse_attention_context(m, seq)
        local_pairs = seq * _local_context_tokens(m, seq)
    full_work = full_layers * full_width * full_pairs
    local_work = local_layers * local_width * local_pairs
    linear_work = _linear_attention_work(m, seq)
    dot_product_work = 4 * pr * (full_work + local_work)
    indexer_work = _sparse_indexer_work(m, pr, seq, prefill=True)
    recurrent_work = 2 * pr * linear_work
    return (dot_product_work + indexer_work + recurrent_work) * _pp_peak_fraction(m, pp)
