"""Engine inference geometry."""

from __future__ import annotations

import math
from functools import lru_cache

from data import Model
from data.text_geometry import INDEX_TAIL_BYTES_PER_SLOT, LAYER_PATTERNS
from engine.inference.parallelism import kv_shards_for_heads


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


def _kv_projection_count(m: Model, global_layer: bool = True) -> int:
    """Distinct projection weights, independent of the number of cache tensors."""
    return 1 if global_layer and m.shared_key_value else 2


# DeepSeek V4 Pro 0813 / Flash 0731 inference/model.py:450-480. Unlike
# concatenated MLA, these models rotate channels *inside* the 512-wide row.
_INLINE_ROPE_MODELS = frozenset({"deepseek-v4-pro", "deepseek-v4-flash"})


# Pure geometry caches use the immutable catalog key. Byte/state caches also use
# the artifact/cache/runtime configuration so assignments cannot reuse each other's
# KV or recurrent-state sizes. Model.key always remains its catalog identity.
_KV_ELEMS_CACHE: dict[tuple[str, bool], int] = {}
_KV_BYTES_CACHE: dict[tuple[str, str, bool], float] = {}
_PP_PEAK_CACHE: dict[tuple[str, int], float] = {}
_LINEAR_STATE_CACHE: dict[tuple[str, str, int], float] = {}
_REPLICA_KV_CACHE: dict[tuple[str, float, str, int, int, int], float] = {}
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
    if m.key in _INLINE_ROPE_MODELS:
        return m.head_dim
    if m.is_mla:
        return m.mla_kv_dim + m.mla_rope_dim
    if global_layer:
        heads = _kv_heads_for_layer(m, global_layer=True)
        head_dim = m.global_head_dim or m.head_dim
    elif m.local_attention_layers > 0:
        heads = _kv_heads_for_layer(m, global_layer=False)
        head_dim = m.local_kv_head_size
    else:
        heads = m.kv_heads
        head_dim = m.head_dim
    # Gemma's full-layer projection weights can be tied, but the normalized
    # value and rotated key are separate buffers (vLLM gemma4.py:659-686).
    return heads * (head_dim + (m.kv_value_head_dim or head_dim))


def _kv_bytes_per_layer(m: Model, prec: str, global_layer: bool = False) -> float:
    cache_key = (m.cache_key, prec, global_layer)
    cached = _KV_BYTES_CACHE.get(cache_key)
    if cached is not None:
        return cached
    value = _kv_elems_per_layer(m, global_layer=global_layer) * m.kv_cache_bytes_per_elem(prec)
    if m.key in _INLINE_ROPE_MODELS and m.kv_cache_bytes_per_elem(prec) == 1:
        # Conservative fp8_ds_mla layout (vLLM deepseek_v4/attention.py:822-844).
        # 448 FP8 channels + 64 BF16 RoPE + 8 scale bytes. Plain per-tensor
        # FP8 can use 512 bytes. Allocator page alignment is not per-row data.
        value = 448 + 64 * 2 + 8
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


def sparse_index_rows(m: Model, seq_len: float, *, resident: bool = False) -> float:
    """Index keys scanned by one indexer, excluding its fixed raw-key ring."""
    seq = max(float(seq_len), 0.0)
    ratio = m.sparse_indexer_compression_ratio
    if ratio <= 1:
        return seq
    if m.key == "hy4-flash" and not resident:
        # IndexPool scores only groups preceding the query's own group
        # (hy_v4_flash/nvidia/indexpool_prepare.py:151-158).
        return math.floor(max(seq - 1, 0) / ratio)
    if m.key in INDEX_TAIL_BYTES_PER_SLOT:
        # QSA and GLM IndexPool insert only completed groups. An incomplete
        # group remains in the raw ring and is handled separately by decode.
        return math.floor(seq / ratio)
    return math.ceil(seq / ratio)


def sparse_gather_rows(m: Model, seq_len: float) -> float:
    """Selected token rows plus the causal tail of any still-open group."""
    seq = max(float(seq_len), 0.0)
    if m.key == "hy4-flash":
        # One of the 512 groups is reserved for the current causal suffix.
        ratio = m.sparse_indexer_compression_ratio
        prior = sparse_index_rows(m, seq) * ratio
        return min(prior, m.sparse_attention_top_k - ratio) + (seq - prior)
    if m.key in INDEX_TAIL_BYTES_PER_SLOT:
        # QSA and GLM expand top-k completed groups, then append the
        # uncompressed suffix (vLLM qsa_indexer.py and kpool_compress.py).
        tail = seq % m.sparse_indexer_compression_ratio
        return _sparse_attention_context(m, seq - tail) + tail
    return _sparse_attention_context(m, seq)


def _index_bytes_per_key(m: Model, prec: str) -> float:
    if m.sparse_indexer_cache_bytes_per_token > 0:
        return m.sparse_indexer_cache_bytes_per_token
    return m.sparse_indexer_cache_elements_per_compressed_token * m.kv_cache_bytes_per_elem(prec)


def _compressed_indexer_cache_bytes(m: Model, seq_len: float, prec: str) -> float:
    """Growing, unsharded index pool. One stored key can serve many query heads."""
    ratio = m.compressed_attention_indexer_ratio
    rows: float
    if ratio > 0 and not m.sparse_indexer_compression_ratio:
        rows = _attention_compression_ratios(m).count(ratio) * math.floor(max(seq_len, 0) / ratio)
    else:
        rows = m.sparse_indexer_layers * sparse_index_rows(m, seq_len, resident=True)
    return rows * _index_bytes_per_key(m, prec)


def _index_tail_per_layer(m: Model, spec_tokens: int) -> int:
    """Fixed ring per sequence, including any pre-acceptance speculative rows."""
    slot = INDEX_TAIL_BYTES_PER_SLOT.get(m.key, 0)
    if not slot:
        return 0
    span = m.sparse_indexer_compression_ratio + max(0, spec_tokens)
    return slot * (1 << (span - 1).bit_length())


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


def _per_tp_linear_attention_state_bytes_uncached(
    m: Model, prec: str, tp: int, *, extra_history: int = 0
) -> float:
    # Match the planner's head-aligned TP convention; actual runtime convolution
    # sharding and pipeline placement still require calibration.
    short_conv_bytes = (
        m.short_conv_state_elements
        * (1 + extra_history / 2)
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
    conv_len = m.linear_attention_kernel_size - 1 + extra_history
    head_shards = _head_aligned_tp_shards(heads, tp)
    k_head_shards = _head_aligned_tp_shards(k_heads, tp)

    # vLLM mamba_utils.py:198-230,295-318. The matrix is V × K per
    # recurrent head. For Mamba, K is the SSM state width and the two
    # grouped convolution branches are B and C. Above the group count
    # each rank still holds at least one group. GDP repeats K/V per step.
    steps = m.linear_attention_delta_steps or 1
    recurrent_elems = heads * head_dim * m.linear_attention_state_width / head_shards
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
    depth = len(work)
    stages = min(max(pp, 1), depth)
    return max(sum(work[i * depth // stages : (i + 1) * depth // stages]) for i in range(stages))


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
    m: Model,
    pr: int,
    seq_len: float,
    pp: int,
    *,
    prefill: bool,
    query_tokens: float | None = None,
    tp: int = 1,
) -> float:
    layout = m.shared_sparse_attention
    assert layout is not None
    seq = max(seq_len, 0.0)
    replay = min(seq, float(m.compressed_attention_window))
    fresh = seq if query_tokens is None else min(seq, max(0.0, query_tokens))
    work = []
    for i, ratio in enumerate(m.attention_compression_ratios):
        queries = (fresh if i < layout.encoder_layers else min(fresh, replay)) if prefill else 1.0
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
                * tp
            )
        work.append(pr * queries * layer_work)
    return _peak_layer_work(work, pp)


def kv_cache_bytes_for_sequence(m: Model, seq_len: float, prec: str) -> float:
    """Whole-model growing attention cache, including compact index keys."""
    return per_replica_token_kv_cache_bytes(m, seq_len, prec, 1, 1)


def attention_kv_read_bytes_for_sequence(m: Model, seq_len: float, prec: str) -> float:
    """Whole-model gathers and index scans for one query position."""
    return per_replica_token_kv_read_bytes(m, seq_len, prec, 1, 1)


@lru_cache(maxsize=2048)
def _stage_counts(pattern: str, pp: int) -> tuple[tuple[int, int, int, int, int], ...]:
    """Full, window, sparse, index and fixed-state counts by contiguous stage.

    Keep exactly pp stages for uneven depths, using the same balanced boundaries
    as HybridMoE.stage_patterns. A layer with shared selections still reads KV.
    """
    depth = len(pattern)
    stages = max(1, min(pp, depth))
    counts = []
    for i in range(stages):
        group = pattern[i * depth // stages : (i + 1) * depth // stages]
        indexed = group.count("I")
        counts.append(
            (
                group.count("F"),
                group.count("W"),
                indexed + group.count("S"),
                indexed,
                group.count("R") + group.count("C") + group.count("M"),
            )
        )
    return tuple(counts)


def _compressed_stage_bytes(m: Model, seq: float, prec: str, pp: int, *, read: bool) -> float:
    """Peak compressed cache or gather bytes. Joint latents replicate over TP."""
    layout = m.shared_sparse_attention
    if layout is not None:
        local = _shared_sparse_local_cache_bytes(m, seq)
        if not read:
            # Shared global stores can feed consumers across stage boundaries.
            return _shared_sparse_global_cache_bytes(m, seq) + local * _pp_peak_fraction(m, pp)
        per_layer = []
        for i, ratio in enumerate(m.attention_compression_ratios):
            work = local / m.layers
            if ratio:
                work += (
                    min(math.floor(seq / ratio), m.sparse_attention_top_k)
                    * layout.main_bytes_per_row
                )
            if i in layout.index_source_layers:
                work += _shared_sparse_index_rows(m, seq, i) * layout.index_bytes_per_row
            per_layer.append(work)
        return _peak_layer_work(per_layer, pp)

    rows = _compressed_attention_main_read_rows if read else _compressed_attention_rows
    row_size = _kv_bytes_per_layer(m, prec, True)
    ratio = m.compressed_attention_indexer_ratio
    index = math.floor(seq / ratio) * _index_bytes_per_key(m, prec) if ratio else 0
    return _peak_layer_work(
        [
            rows(m, seq, r) * row_size + (index if r == ratio else 0)
            for r in _attention_compression_ratios(m)
        ],
        pp,
    )


def _rank_cache_bytes(
    m: Model,
    seq_len: float,
    prec: str,
    pp: int,
    tp: int,
    *,
    read: bool = False,
    include_state: bool = False,
    spec_tokens: int = 0,
) -> float:
    """Peak bytes on a single tensor rank, for one sequence or query.

    Rank-local K/V follows each projection's sharding. Each rank keeps its
    own index keys and absorbed MLA latent. Sum colocated buffers *before*
    maximizing across stages, since a state-heavy stage can have fewer KVs.
    """
    seq = max(float(seq_len), 0.0)
    if not read and (recipe := m.spark_recipe):
        # The pool's rank-local allocation already includes any TP/CP
        # partition. Fixed state and local rings are budgeted separately.
        return seq * recipe.bytes_per_token
    state = per_tp_linear_attention_state_bytes(m, prec, tp) if include_state else 0.0
    if state and spec_tokens > 0 and m.serving_runtime == "vllm" and not m.hybrid_moe:
        # vLLM 5d3e67d5 mamba/abstract.py:129-150, mamba_utils.py:221-352.
        # Without ReplaySSM every speculative position needs a rollback
        # slot. Convolution history extends by k. Neither affects base reads.
        state = (1 + spec_tokens) * _per_tp_linear_attention_state_bytes_uncached(
            m, prec, tp, extra_history=spec_tokens
        )
    if m.attention_compression_ratios:
        return _compressed_stage_bytes(m, seq, prec, pp, read=read) + state * _pp_peak_fraction(
            m, pp
        )

    global_shards = 1 if m.is_mla else kv_shards_for_heads(_kv_heads_for_layer(m, True), tp)
    row = _kv_bytes_per_layer(m, prec, True) / global_shards
    window = 0.0
    if m.local_attention_layers:
        local_shards = 1 if m.is_mla else kv_shards_for_heads(_kv_heads_for_layer(m), tp)
        # A sliding attention mask does not imply a sliding allocation.
        # OpenAI Metal reserves FP32 KV for every position on all blocks.
        length = _local_context_tokens(m, seq)
        if not read and m.local_recipe and m.local_recipe.full_window_cache:
            length = seq
        window = length * _kv_bytes_per_layer(m, prec) / local_shards

    full = seq * row
    sparse = sparse_gather_rows(m, seq) * row if read else full
    index = 0.0
    if m.sparse_indexer_layers:
        index = sparse_index_rows(m, seq, resident=not read) * _index_bytes_per_key(m, prec)
        if include_state:
            index += _index_tail_per_layer(m, spec_tokens)

    # Consumers can be on different stages from their K/V producers. Keep
    # the complete shared pool on every stage in the absence of a runtime
    # transfer contract. Only reads follow the full consumer schedule.
    shared = m.local_kv_layers >= 0 and m.kv_layer_count < m.attention_layer_count
    if shared and not read:
        global_count, local_count = _split_attention_layers(m.kv_layer_count, m.local_kv_layers)
        return global_count * full + local_count * window + m.sparse_indexer_layers * index + state

    pattern = LAYER_PATTERNS.get(m.key)
    if pattern:
        state_layers = m.linear_attention_layer_count or pattern.count("C")
        per_state = state / state_layers if state_layers else 0.0
        return max(
            f * full + w * window + s * sparse + i * index + r * per_state
            for f, w, s, i, r in _stage_counts(pattern, pp)
        )

    if m.hybrid_moe:
        # Keep each GDP or sparse mixer with its feed-forward sublayer.
        per_state = state / m.linear_attention_layer_count
        return max(
            stage.count("*") * (sparse + index) + stage.count("M") * per_state
            for stage in m.hybrid_moe.stage_patterns(max(1, min(pp, m.pipeline_blocks)))
        )

    # Homogeneous stacks and legacy models with no published layer order.
    # Shared attention reads every consumer, even when it writes no new KV.
    global_count, local_count = _split_attention_layers(
        m.attention_layer_count if read else m.kv_layer_count,
        m.local_attention_layers if read or m.local_kv_layers < 0 else m.local_kv_layers,
    )
    return (
        global_count * sparse + local_count * window + m.sparse_indexer_layers * index + state
    ) * _pp_peak_fraction(m, pp)


def per_replica_kv_cache_bytes(
    m: Model, seq_len: float, prec: str, pp: int, tp: int, *, spec_tokens: int = 0
) -> float:
    """Peak per-rank capacity cost of one sequence, including fixed buffers."""
    cache_key = (m.cache_key, float(seq_len), prec, int(pp), int(tp), spec_tokens)
    cached = _REPLICA_KV_CACHE.get(cache_key)
    if cached is not None:
        return cached
    value = _per_replica_kv_cache_bytes_uncached(m, seq_len, prec, pp, tp, spec_tokens=spec_tokens)
    if len(_REPLICA_KV_CACHE) >= _REPLICA_KV_CACHE_MAX:
        _REPLICA_KV_CACHE.clear()
    _REPLICA_KV_CACHE[cache_key] = value
    return value


def per_replica_token_kv_cache_bytes(
    m: Model, seq_len: float, prec: str, pp: int, tp: int
) -> float:
    """Peak growing attention cache, excluding recurrent state and raw index rings."""
    return _rank_cache_bytes(m, seq_len, prec, pp, tp)


def per_replica_token_kv_read_bytes(m: Model, seq_len: float, prec: str, pp: int, tp: int) -> float:
    """Per-rank HBM gathers and index scans, excluding cache update traffic."""
    return _rank_cache_bytes(m, seq_len, prec, pp, tp, read=True)


def per_replica_recurrent_state_bytes(m: Model, prec: str, pp: int, tp: int) -> float:
    """Peak fixed recurrent/conv state on a rank, for decode state traffic."""
    state = per_tp_linear_attention_state_bytes(m, prec, tp)
    pattern = LAYER_PATTERNS.get(m.key)
    if pattern and state:
        state_layers = m.linear_attention_layer_count or pattern.count("C")
        return max(counts[-1] for counts in _stage_counts(pattern, pp)) * state / state_layers
    if m.hybrid_moe:
        stages = m.hybrid_moe.stage_patterns(max(1, min(pp, m.pipeline_blocks)))
        return max(stage.count("M") for stage in stages) * state / m.linear_attention_layer_count
    return state * _pp_peak_fraction(m, pp)


def _per_replica_kv_cache_bytes_uncached(
    m: Model, seq_len: float, prec: str, pp: int, tp: int, *, spec_tokens: int = 0
) -> float:
    return _rank_cache_bytes(m, seq_len, prec, pp, tp, include_state=True, spec_tokens=spec_tokens)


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
    if m.key in _INLINE_ROPE_MODELS:
        return 4.0 * m.head_dim
    if m.is_mla and m.mla_kv_dim > 0:
        return 2.0 * (2 * m.mla_kv_dim + m.mla_rope_dim)
    qk_dim = m.global_head_dim or m.head_dim
    value_dim = m.attention_value_head_dim or qk_dim
    return 2.0 * (qk_dim + value_dim)
