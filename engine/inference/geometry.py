"""Engine inference geometry."""

from __future__ import annotations

import math

from data import (
    Model,
)
from engine.inference.parallelism import kv_shards, kv_shards_for_heads


def kv_bytes_per_token(m: Model, prec: str) -> float:
    """Initial KV allocation slope for one token, before any sliding-window cap.

    Keep this readout on the same canonical path as sequence-level budgeting so MLA's
    joint latent representation and local/global layer splits cannot drift apart.
    """
    return kv_cache_bytes_for_sequence(m, 1.0, prec)


def _split_attention_layers(total_layers: int, local_layers: int) -> tuple[int, int]:
    local = min(max(local_layers, 0), max(total_layers, 0))
    return max(total_layers - local, 0), local


def _local_context_tokens(m: Model, seq_len: float) -> float:
    if m.local_attention_window <= 0:
        return max(seq_len, 0.0)
    return min(max(seq_len, 0.0), float(m.local_attention_window))


def _kv_projection_count(m: Model) -> int:
    return 1 if m.shared_key_value else 2


# Pure geometry caches use the immutable catalog key. Byte/state caches also use
# the artifact/cache/runtime configuration so assignments cannot reuse each other's
# KV or recurrent-state sizes. Model.key always remains its catalog identity.
_KV_ELEMS_CACHE: dict[tuple[str, bool], int] = {}
_KV_BYTES_CACHE: dict[tuple[str, str, bool], float] = {}
_PP_PEAK_CACHE: dict[tuple[str, int], float] = {}
_LINEAR_STATE_CACHE: dict[tuple[str, str, int], float] = {}
_REPLICA_KV_CACHE: dict[tuple[str, float, str, int, int], float] = {}
# seq_len is a continuous key, so this one needs a ceiling; the others are bounded
# by catalog size (~115 models x a handful of precisions and ranks).
_REPLICA_KV_CACHE_MAX = 100_000


def _kv_heads_for_layer(m: Model, global_layer: bool = False) -> int:
    if global_layer and m.global_kv_heads > 0:
        return m.global_kv_heads
    if not global_layer and m.local_attention_layers > 0:
        return m.local_kv_head_count
    return m.kv_heads


def _kv_elems_per_layer(m: Model, global_layer: bool = False) -> int:
    cache_key = (m.key, global_layer)
    cached = _KV_ELEMS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    _KV_ELEMS_CACHE[cache_key] = value = _kv_elems_per_layer_uncached(m, global_layer)
    return value


def _kv_elems_per_layer_uncached(m: Model, global_layer: bool = False) -> int:
    if m.is_mla:
        return m.mla_kv_dim + m.mla_rope_dim
    if global_layer and m.global_kv_heads > 0:
        heads = _kv_heads_for_layer(m, global_layer=True)
        head_dim = m.global_head_dim or m.head_dim
    elif not global_layer and m.local_attention_layers > 0:
        heads = _kv_heads_for_layer(m, global_layer=False)
        head_dim = m.local_kv_head_size
    else:
        heads = m.kv_heads
        head_dim = m.head_dim
    if m.shared_key_value:
        return heads * head_dim
    return heads * (head_dim + (m.kv_value_head_dim or head_dim))


def _kv_bytes_per_layer(m: Model, prec: str, global_layer: bool = False) -> float:
    cache_key = (m.cache_key, prec, global_layer)
    cached = _KV_BYTES_CACHE.get(cache_key)
    if cached is not None:
        return cached
    value = _kv_elems_per_layer(m, global_layer=global_layer) * m.kv_cache_bytes_per_elem(prec)
    if m.hybrid_moe and m.kv_cache_bytes_per_elem(prec) == 1:
        # Mistral sparse_mqa_fp8_cache.py stores one FP32 scale / 128 values.
        value += 4 * (value // 128)
    _KV_BYTES_CACHE[cache_key] = value
    return value


def _attention_compression_ratios(m: Model) -> tuple[int, ...]:
    """Return target-layer compression ratios, excluding attached draft layers."""
    ratios = tuple(max(int(ratio), 0) for ratio in m.attention_compression_ratios)
    return ratios[: max(int(m.attention_layer_count), 0)]


def _compressed_attention_rows(m: Model, seq_len: float, ratio: int) -> float:
    """Resident main-KV rows for one compressed-attention layer.

    DeepSeek V4 keeps an uncompressed live window beside each compressed pool.
    Compression happens at complete ratio-sized boundaries, so ``floor`` keeps
    short sequences from receiving a compressed row before one exists.
    """
    seq = max(float(seq_len), 0.0)
    window = min(seq, float(max(int(m.compressed_attention_window), 0)))
    if ratio <= 0:
        return window if m.compressed_attention_window > 0 else seq
    return window + math.floor(seq / ratio)


def _compressed_attention_main_read_rows(m: Model, seq_len: float, ratio: int) -> float:
    """Main-attention rows gathered for one query at one target layer."""
    seq = max(float(seq_len), 0.0)
    window = min(seq, float(max(int(m.compressed_attention_window), 0)))
    if ratio <= 0:
        return window if m.compressed_attention_window > 0 else seq
    compressed = float(math.floor(seq / ratio))
    if ratio == m.compressed_attention_indexer_ratio and m.sparse_attention_top_k > 0:
        compressed = min(compressed, float(m.sparse_attention_top_k))
    return window + compressed


def _compressed_indexer_cache_bytes(m: Model, seq_len: float, prec: str) -> float:
    """Resident/read bytes for compact sparse-indexer keys over full context."""
    pool_ratio = max(int(m.sparse_indexer_compression_ratio), 0)
    ratio = pool_ratio or max(int(m.compressed_attention_indexer_ratio), 0)
    bytes_per_key = max(float(m.sparse_indexer_cache_bytes_per_token), 0.0)
    if bytes_per_key <= 0:
        key_elems = max(int(m.sparse_indexer_cache_elements_per_compressed_token), 0)
        bytes_per_key = key_elems * m.kv_cache_bytes_per_elem(prec)
    if ratio <= 0 or bytes_per_key <= 0:
        return 0.0
    if pool_ratio > 0:
        # IndexPool retains a tail key for a partial final group.
        compressed_rows = math.ceil(max(float(seq_len), 0.0) / ratio)
        indexer_layers = max(int(m.sparse_indexer_layers), 0)
    else:
        compressed_rows = math.floor(max(float(seq_len), 0.0) / ratio)
        indexer_layers = sum(
            1 for layer_ratio in _attention_compression_ratios(m) if layer_ratio == ratio
        )
    return indexer_layers * compressed_rows * bytes_per_key


def linear_attention_state_bytes(m: Model, prec: str) -> float:
    return _per_tp_linear_attention_state_bytes_uncached(m, prec, 1)


def _head_aligned_tp_shards(heads: int, tp: int) -> int:
    """Conservative number of head-aligned state shards represented by the schema."""
    return max(math.gcd(max(int(heads), 1), max(int(tp), 1)), 1)


def per_tp_linear_attention_state_bytes(m: Model, prec: str, tp: int) -> float:
    """Per-rank recurrent/conv state using the model's explicit linear-head schema.

    Linear recurrent state is partitioned over its query/value heads, while the
    convolution K/V state is partitioned over its (possibly different) K-head axis.
    Using head-aligned shard counts avoids over-sharding state when TP exceeds or is
    not divisible into either schema dimension.
    """
    cache_key = (m.cache_key, prec, int(tp))
    cached = _LINEAR_STATE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    _LINEAR_STATE_CACHE[cache_key] = value = _per_tp_linear_attention_state_bytes_uncached(
        m, prec, tp
    )
    return value


def _per_tp_linear_attention_state_bytes_uncached(m: Model, prec: str, tp: int) -> float:
    # Match the planner's head-aligned TP convention; actual runtime convolution
    # sharding and pipeline placement still require calibration.
    short_conv_bytes = (
        m.short_conv_state_elements
        * m.convolution_bytes_per_elem(prec)
        / _head_aligned_tp_shards(m.num_heads, tp)
    )
    layers = m.linear_attention_layer_count
    if layers <= 0:
        return short_conv_bytes

    heads = m.linear_attention_head_count
    head_dim = m.linear_attention_head_size
    k_heads = m.linear_attention_k_head_count
    k_head_dim = m.linear_attention_k_head_size
    conv_len = m.linear_attention_kernel_size - 1
    head_shards = _head_aligned_tp_shards(heads, tp)
    k_head_shards = _head_aligned_tp_shards(k_heads, tp)

    # GDP keeps one V × K matrix per head, with one query and a K/V pair
    # for each delta step in the causal convolution. Retain the square-state
    # convention for models without a GDP profile.
    steps = m.linear_attention_delta_steps or 1
    state_width = k_head_dim if m.linear_attention_delta_steps else head_dim
    recurrent_elems = heads * head_dim * state_width / head_shards
    conv_elems = conv_len * (
        steps * heads * head_dim / head_shards + (1 + steps) * k_heads * k_head_dim / k_head_shards
    )
    return short_conv_bytes + layers * (
        recurrent_elems * m.recurrent_bytes_per_elem(prec)
        + conv_elems * m.convolution_bytes_per_elem(prec)
    )


def _shared_sparse_global_cache_bytes(m: Model, seq_len: float) -> float:
    layout = m.shared_sparse_attention
    assert layout is not None
    seq = max(float(seq_len), 0.0)
    rows = sum(math.floor(seq / m.attention_compression_ratios[i]) for i in layout.kv_source_layers)
    return rows * (layout.main_bytes_per_row + layout.index_bytes_per_row)


def _shared_sparse_local_cache_bytes(m: Model, seq_len: float) -> float:
    layout = m.shared_sparse_attention
    assert layout is not None
    return (
        m.layers
        * min(max(seq_len, 0.0), m.compressed_attention_window)
        * layout.local_bytes_per_row
    )


def _shared_sparse_index_rows(m: Model, seq_len: float, layer: int) -> float:
    layout = m.shared_sparse_attention
    assert layout is not None
    rows = math.floor(max(seq_len, 0.0) / m.attention_compression_ratios[layer])
    if layer > layout.candidate_source_layer:
        return min(rows, layout.candidate_tokens)
    return float(rows)


def _peak_layer_work(work: list[float], pp: int) -> float:
    """Busiest contiguous stage, including CED's unequal encoder/decoder work."""
    width = math.ceil(len(work) / min(max(pp, 1), len(work)))
    return max(sum(work[i : i + width]) for i in range(0, len(work), width))


def prefill_parameter_tokens(m: Model, seq_len: float, pp: int = 1) -> float:
    """Parameter-token work, including a bounded decoder replay for CED."""
    seq = max(seq_len, 0.0)
    layout = m.shared_sparse_attention
    if m.hybrid_moe:
        # Only the last prompt position needs a vocabulary projection.
        return (
            m.prefill_active_params * seq + m.hidden_size * m.hybrid_moe.vocab_size * min(seq, 1)
        ) * _pp_peak_fraction(m, pp)
    if layout is None:
        return (
            (m.prefill_active_params or m.active_params)
            * seq
            * _pp_peak_fraction(m, pp)
            * max(m.parameter_passes, 1.0)
        )
    encoder = layout.encoder_layers
    replay = min(seq, float(m.compressed_attention_window))
    work = [m.prefill_active_params / encoder * seq] * encoder
    work += [(m.active_params - m.prefill_active_params) / (m.layers - encoder) * replay] * (
        m.layers - encoder
    )
    return _peak_layer_work(work, pp)


def _shared_sparse_attention_work(
    m: Model, pr: int, seq_len: float, pp: int, *, prefill: bool
) -> float:
    layout = m.shared_sparse_attention
    assert layout is not None
    seq = max(seq_len, 0.0)
    replay = min(seq, float(m.compressed_attention_window))
    work = []
    for i, ratio in enumerate(m.attention_compression_ratios):
        queries = (seq if i < layout.encoder_layers else replay) if prefill else 1.0
        # Conservative rectangle at final context, including decoder replay's
        # access to the complete encoder-generated global pool.
        rows = replay + (min(math.floor(seq / ratio), m.sparse_attention_top_k) if ratio else 0)
        layer_work = m.attention_query_head_count * _attention_row_flops_per_head(m) * rows
        if i in layout.index_source_layers:
            layer_work += (
                2
                * m.sparse_indexer_heads
                * m.sparse_indexer_head_dim
                * _shared_sparse_index_rows(m, seq, i)
            )
        work.append(pr * queries * layer_work)
    return _peak_layer_work(work, pp)


def kv_cache_bytes_for_sequence(m: Model, seq_len: float, prec: str) -> float:
    seq = max(float(seq_len), 0.0)
    if m.shared_sparse_attention is not None:
        return _shared_sparse_global_cache_bytes(m, seq) + _shared_sparse_local_cache_bytes(m, seq)
    compression_ratios = _attention_compression_ratios(m)
    if compression_ratios:
        main_kv = sum(
            _compressed_attention_rows(m, seq, ratio) for ratio in compression_ratios
        ) * _kv_bytes_per_layer(m, prec, global_layer=True)
        return main_kv + _compressed_indexer_cache_bytes(m, seq, prec)
    full_layers, local_layers = _split_attention_layers(
        m.kv_layer_count,
        m.local_kv_layers if m.local_kv_layers >= 0 else m.local_attention_layers,
    )
    main_kv = full_layers * seq * _kv_bytes_per_layer(
        m, prec, global_layer=True
    ) + local_layers * _local_context_tokens(m, seq) * _kv_bytes_per_layer(
        m, prec, global_layer=False
    )
    return main_kv + _compressed_indexer_cache_bytes(m, seq, prec)


def attention_kv_read_bytes_for_sequence(m: Model, seq_len: float, prec: str) -> float:
    """Per-query attention/indexer HBM reads for one sequence.

    Residency and read traffic coincide for ordinary dense attention. Explicit
    compressed sparse layouts instead gather only their live window plus selected
    or heavily-compressed main-KV rows, while the compact indexer cache still scans
    the full compressed context.
    """
    layout = m.shared_sparse_attention
    if layout is not None:
        seq = max(seq_len, 0.0)
        # Shared residency does not eliminate each consumer layer's gathers.
        main_rows = sum(
            min(math.floor(seq / ratio), m.sparse_attention_top_k)
            for ratio in m.attention_compression_ratios
            if ratio > 0
        )
        index_rows = sum(_shared_sparse_index_rows(m, seq, i) for i in layout.index_source_layers)
        return (
            _shared_sparse_local_cache_bytes(m, seq)
            + main_rows * layout.main_bytes_per_row
            + index_rows * layout.index_bytes_per_row
        )
    compression_ratios = _attention_compression_ratios(m)
    if compression_ratios:
        main_kv = sum(
            _compressed_attention_main_read_rows(m, seq_len, ratio) for ratio in compression_ratios
        ) * _kv_bytes_per_layer(m, prec, global_layer=True)
        return main_kv + _compressed_indexer_cache_bytes(m, seq_len, prec)
    if m.local_kv_layers >= 0:
        full, local = _split_attention_layers(m.attention_layer_count, m.local_attention_layers)
        return (
            full * _sparse_attention_context(m, seq_len) * _kv_bytes_per_layer(m, prec, True)
            + local * _local_context_tokens(m, seq_len) * _kv_bytes_per_layer(m, prec)
            + _compressed_indexer_cache_bytes(m, seq_len, prec)
        )
    if m.sparse_attention_top_k <= 0:
        return kv_cache_bytes_for_sequence(m, seq_len, prec)
    seq = max(float(seq_len), 0.0)
    full_layers, local_layers = _split_attention_layers(
        m.kv_layer_count,
        m.local_kv_layers if m.local_kv_layers >= 0 else m.local_attention_layers,
    )
    selected_rows = min(seq, float(m.sparse_attention_top_k))
    main_kv = full_layers * selected_rows * _kv_bytes_per_layer(
        m, prec, global_layer=True
    ) + local_layers * _local_context_tokens(m, seq) * _kv_bytes_per_layer(
        m, prec, global_layer=False
    )
    return main_kv + _compressed_indexer_cache_bytes(m, seq, prec)


def per_replica_kv_cache_bytes(m: Model, seq_len: float, prec: str, pp: int, tp: int) -> float:
    cache_key = (m.cache_key, float(seq_len), prec, int(pp), int(tp))
    cached = _REPLICA_KV_CACHE.get(cache_key)
    if cached is not None:
        return cached
    value = _per_replica_kv_cache_bytes_uncached(m, seq_len, prec, pp, tp)
    if len(_REPLICA_KV_CACHE) >= _REPLICA_KV_CACHE_MAX:
        _REPLICA_KV_CACHE.clear()
    _REPLICA_KV_CACHE[cache_key] = value
    return value


def _sparse_mqa(m: Model) -> bool:
    # The single KV head and its sparse index are both replicated across TP.
    return (
        m.kv_heads == 1
        and m.sparse_attention_top_k > 0
        and not m.local_attention_layers
        and not m.is_mla
    )


def per_replica_token_kv_cache_bytes(
    m: Model, seq_len: float, prec: str, pp: int, tp: int
) -> float:
    """Per-rank, token-growing attention KV for one sequence.

    Recurrent/linear-attention state is deliberately excluded.  The two kinds of
    state have the same residency lifetime but different decode traffic: attention
    reads the existing KV once per verified query position, while a fused recurrent
    block loads one initial state and stores one final state for the whole block.
    """
    pp = max(pp, 1)
    pp_fraction = _pp_peak_fraction(m, pp)
    if m.shared_sparse_attention is not None:
        # A shared global pool can be consumed on multiple PP stages. Charge
        # the full pool on each stage rather than dividing it by layer count.
        return (
            _shared_sparse_global_cache_bytes(m, seq_len)
            + _shared_sparse_local_cache_bytes(m, seq_len) * pp_fraction
        ) / kv_shards(m, tp)
    if m.is_mla or _sparse_mqa(m):
        token_cache = kv_cache_bytes_for_sequence(m, seq_len, prec) / kv_shards(m, tp)
    else:
        full_layers, local_layers = _split_attention_layers(
            m.kv_layer_count,
            m.local_kv_layers if m.local_kv_layers >= 0 else m.local_attention_layers,
        )
        full_cache = (
            full_layers * max(float(seq_len), 0.0) * _kv_bytes_per_layer(m, prec, global_layer=True)
        )
        local_cache = (
            local_layers
            * _local_context_tokens(m, seq_len)
            * _kv_bytes_per_layer(m, prec, global_layer=False)
        )
        token_cache = full_cache / kv_shards_for_heads(
            _kv_heads_for_layer(m, global_layer=True), tp
        ) + local_cache / kv_shards_for_heads(_kv_heads_for_layer(m, global_layer=False), tp)
    # A KV producer and its consumers can lie on different pipeline stages.
    # Without a runtime placement contract, reserve the shared pool on each
    # stage rather than pretending it partitions evenly by layer count.
    shared_producers = m.local_kv_layers >= 0 and m.kv_layer_count < m.attention_layer_count
    return token_cache * (1.0 if shared_producers else pp_fraction)


def per_replica_token_kv_read_bytes(m: Model, seq_len: float, prec: str, pp: int, tp: int) -> float:
    """Per-rank HBM reads for one sequence and one decode query position."""
    if m.local_kv_layers >= 0 and not m.is_mla:
        # Shared K/V reduces residency, not the number of attention consumers.
        # Conservatively charge a read at every consumer (no inter-layer fusion).
        full, local = _split_attention_layers(m.attention_layer_count, m.local_attention_layers)
        full_bytes = full * max(seq_len, 0.0) * _kv_bytes_per_layer(m, prec, True)
        local_bytes = local * _local_context_tokens(m, seq_len) * _kv_bytes_per_layer(m, prec)
        return (
            full_bytes / kv_shards_for_heads(_kv_heads_for_layer(m, True), tp)
            + local_bytes / kv_shards_for_heads(_kv_heads_for_layer(m), tp)
        ) * _pp_peak_fraction(m, max(pp, 1))
    if _sparse_mqa(m) or (
        m.is_mla and m.local_kv_layers >= 0 and m.shared_sparse_attention is None
    ):
        return (
            attention_kv_read_bytes_for_sequence(m, seq_len, prec)
            * _pp_peak_fraction(m, max(pp, 1))
            / kv_shards(m, tp)
        )
    if not _attention_compression_ratios(m):
        return per_replica_token_kv_cache_bytes(m, seq_len, prec, pp, tp)
    pp_fraction = _pp_peak_fraction(m, max(pp, 1))
    read_bytes = attention_kv_read_bytes_for_sequence(m, seq_len, prec)
    return read_bytes * pp_fraction / kv_shards(m, tp)


def per_replica_recurrent_state_bytes(m: Model, prec: str, pp: int, tp: int) -> float:
    """Per-rank fixed recurrent/conv state resident for one sequence."""
    return per_tp_linear_attention_state_bytes(m, prec, tp) * _pp_peak_fraction(m, max(pp, 1))


def _per_replica_kv_cache_bytes_uncached(
    m: Model, seq_len: float, prec: str, pp: int, tp: int
) -> float:
    return per_replica_token_kv_cache_bytes(
        m, seq_len, prec, pp, tp
    ) + per_replica_recurrent_state_bytes(m, prec, pp, tp)


def attention_residual_scratch_bytes(
    m: Model, seq_len: float, prec: str, pp: int, tp: int
) -> float:
    """Conservative per-rank prefill scratch for block attention residuals.

    AttnRes retains several full-width activation sources across layer blocks.  The
    catalog records their count but not kernel liveness/checkpointing details, so the
    closed-form guard assumes every source is live in BF16.  Tokens are sequence-
    sharded across TP ranks and source-producing layers are sharded across PP stages.
    This is intentionally a capacity guard, not a claim about a specific runtime's
    allocator peak; users can calibrate remaining non-KV memory from measurements.
    """
    sources = max(int(getattr(m, "attention_residual_source_count", 0)), 0)
    if sources <= 0 or seq_len <= 0:
        return 0.0
    activation_bpe = max(2.0, float(m.kv_cache_bytes_per_elem(prec)))
    return (
        sources
        * max(float(seq_len), 0.0)
        * max(int(m.hidden_size), 1)
        * activation_bpe
        * _pp_peak_fraction(m, max(pp, 1))
        / max(int(tp), 1)
    )


def _pp_peak_fraction(m: Model, pp: int) -> float:
    """Conservative fraction of layer-distributed work/memory on the busiest PP stage."""
    cache_key = (m.key, int(pp))
    cached = _PP_PEAK_CACHE.get(cache_key)
    if cached is not None:
        return cached
    layers = max(int(m.pipeline_blocks), 1)
    stages = min(max(int(pp), 1), layers)
    _PP_PEAK_CACHE[cache_key] = value = math.ceil(layers / stages) / layers
    return value


def _pp_bubble_multiplier(pp: int, microbatches: int) -> float:
    """Classic pipeline fill/drain tax: (microbatches + stages - 1) / microbatches."""
    stages = max(int(pp), 1)
    microbatches = max(int(microbatches), 1)
    return 1.0 + (stages - 1) / microbatches


def _sparse_attention_context(m: Model, seq_len: float) -> float:
    seq = max(seq_len, 0.0)
    top_k = max(int(m.sparse_attention_top_k), 0)
    return min(seq, float(top_k)) if top_k > 0 else seq


def _attention_row_flops_per_head(m: Model) -> float:
    """QK + AV FLOPs charged per query head per attended KV row.

    Dense attention pays 4*head_dim (two multiply-adds of head_dim width: one
    QK score dot, one AV output accumulation).  Absorbed-MLA decode instead
    scores each query head against the joint latent+rope key
    (mla_kv_dim + mla_rope_dim multiply-adds) and accumulates the softmax
    output over the latent value (mla_kv_dim multiply-adds), so the row width
    follows the latent geometry, not head_dim.
    """
    if m.is_mla and m.mla_kv_dim > 0:
        return 2.0 * (2 * m.mla_kv_dim + m.mla_rope_dim)
    qk_dim = m.global_head_dim or m.head_dim
    value_dim = m.attention_value_head_dim or qk_dim
    return 2.0 * (qk_dim + value_dim)
