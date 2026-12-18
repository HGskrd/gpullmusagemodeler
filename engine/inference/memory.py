"""Engine inference memory."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    GPU,
    Model,
)
from domain.efficiency import EfficiencyParams
from engine.inference.execution import gpu_flops, model_gpu_flops, resolve_execution
from engine.inference.geometry import (
    _peak_layer_work,
    _pp_peak_fraction,
    per_replica_kv_cache_bytes,
    per_replica_token_kv_cache_bytes,
)
from engine.inference.parallelism import pp_supported, tp_supported
from engine.inference.results import MemoryResult
from engine.inference.speculation import SpecRuntime


def profiled_non_kv_bytes(tp: int, profiled_non_kv_gb: float) -> float:
    base = max(profiled_non_kv_gb, 0.0) * 1e9
    if tp <= 1:
        return base
    # Wider TP tends to need more per-GPU scratch and collective buffering.
    return base * (1.0 + 0.12 * math.log2(tp))


def per_gpu_weight_budget(g: GPU, mu: float, profiled_non_kv_gb: float, tp: int = 1) -> float:
    return max(g.mem * mu - profiled_non_kv_bytes(tp, profiled_non_kv_gb), 0.0)


def peak_stage_weight_bytes(m: Model, prec: str, pp: int) -> float:
    """GPU weights on the busiest stage; host tables consume no VRAM."""
    if m.hybrid_moe:
        return max(m.hybrid_moe.stage_bytes(m.hidden_size, 1, pp, m.conversion_bpp(prec)))
    tables = m.conditional_memory_layers
    if not tables or m.conditional_memory_on_host:
        return m.gpu_weight_bytes(prec) * _pp_peak_fraction(m, pp)
    conditional = m.conditional_memory_weight_bytes
    # Keep the tables on their owning layers. The backbone may have been
    # expanded to BF16 after loading a smaller checkpoint.
    ordinary_per_layer = max(m.gpu_weight_bytes(prec) - conditional, 0.0) / m.layers
    return _peak_layer_work(
        [
            ordinary_per_layer + (conditional / len(tables) if i in tables else 0)
            for i in range(m.layers)
        ],
        pp,
    )


def draft_state_bytes(spec: SpecRuntime, pp: int, tp: int) -> float:
    """Fixed recurrent and convolution histories per sequence on the busiest rank."""
    state = spec.profile.draft_recurrent
    if not state:
        return 0.0
    values = state.value_heads / math.gcd(state.value_heads, tp)
    keys = state.key_heads / math.gcd(state.key_heads, tp)
    matrix = values * state.head_dim**2 * state.matrix_bytes
    conv = (2 * keys + values) * state.head_dim * (state.conv_kernel - 1) * state.conv_bytes
    return math.ceil(state.layers / pp) * (matrix + conv)


def draft_cache_bytes(
    spec: SpecRuntime, seq: float, pp: int, tp: int, target_bytes: float, *, read: bool = False
) -> float:
    """Per-GPU draft cache; explicit geometry is independent of target cache format.

    Layers are conservatively assigned to the busiest pipeline stage. KV heads
    replicate when tensor parallelism exceeds the draft's available KV shards.
    """
    p = spec.profile
    if p.shares_target_kv and not read:
        return 0.0
    heads = getattr(p, "draft_kv_heads", 0)
    if not heads:
        return target_bytes * p.kv_overhead
    window = getattr(p, "draft_window", 0)
    length = max(min(seq, window) if window else seq, 0)
    top_k = p.draft_sparse_top_k
    kv_length = min(length, top_k) if read and top_k else length
    planes = 1 if p.draft_joint_kv else 2
    row = planes * heads * p.draft_head_dim * p.draft_kv_bytes
    if p.draft_index_bytes_per_token and p.draft_kv_bytes == 1:
        row += 4 * (row // 128)
    kv = row * kv_length
    # Each rank scans all index keys, even when the main cache is sharded.
    index = p.draft_index_bytes_per_token * length
    # A standalone draft can have fewer heads than the target. For layouts
    # lacking an exact head split, budget only complete aligned shards.
    shards = math.gcd(heads, tp)
    layers = math.ceil(p.draft_layers / pp)
    # Budget the stage carrying the most full-context layers. Draft blocks
    # with a final global layer must retain its history past the SWA limit.
    full = min(layers, p.draft_full_layers)
    extra = full * max(seq - length, 0) * row / shards
    return layers * (kv / shards + index) + extra + draft_state_bytes(spec, pp, tp)


def draft_flops(g: GPU, m: Model, prec: str, spec: SpecRuntime) -> float:
    draft_precision = getattr(spec.profile, "draft_compute_precision", "")
    return gpu_flops(g, draft_precision) if draft_precision else model_gpu_flops(g, m, prec)


def hybrid_stage_weights(
    m: Model, tp: int, pp: int, prec: str, spec: Optional[SpecRuntime]
) -> tuple[float, ...]:
    """Resident bytes per tensor rank. The MTP block shares the final logits stage."""
    assert m.hybrid_moe
    bpp = m.conversion_bpp(prec)
    parts = list(m.hybrid_moe.stage_bytes(m.hidden_size, tp, pp, bpp))
    if spec and spec.profile.weights_in_target:
        parts[-1] += m.hybrid_moe.draft.bytes(tp, bpp)
    return tuple(parts)


def gdp_state_bytes(m: Model, prec: str, tp: int, k: int) -> tuple[float, float]:
    """Full traversal of the GDP matrices and rollback-capable histories on one rank."""
    heads = m.linear_attention_head_count / tp
    qk, value = m.linear_attention_k_head_size, m.linear_attention_head_size
    layers = m.linear_attention_layer_count
    matrix = heads * value * qk * m.recurrent_bytes_per_elem(prec)
    width = heads * (qk + m.linear_attention_delta_steps * (qk + value))
    conv = width * (m.linear_attention_kernel_size - 1 + k) * m.convolution_bytes_per_elem(prec)
    return layers * matrix, layers * conv


def hybrid_stage_cache_bytes(
    m: Model,
    seq: float,
    prec: str,
    pp: int,
    tp: int,
    spec: Optional[SpecRuntime],
    *,
    tokens_only: bool = False,
) -> tuple[float, ...]:
    """Per-sequence cache on each stage, including the draft on the final stage."""
    assert m.hybrid_moe
    sparse = per_replica_token_kv_cache_bytes(m, seq, prec, 1, tp) / m.kv_layer_count
    state = 0.0
    if not tokens_only:
        k = spec.k if spec else 0
        matrix, conv = gdp_state_bytes(m, prec, tp, k)
        # Each reserved slot has the extended convolution shape, even though
        # only the first slot's history is updated by the verification kernel.
        state = (1 + k) * (matrix + conv) / m.linear_attention_layer_count
    parts = [
        stage.count("M") * state + stage.count("*") * sparse
        for stage in m.hybrid_moe.stage_patterns(pp)
    ]
    if spec:
        parts[-1] += draft_cache_bytes(spec, seq, 1, tp, 0)
    return tuple(parts)


def sequence_capacity(
    m: Model,
    seq: float,
    prec: str,
    pp: int,
    tp: int,
    spec: Optional[SpecRuntime],
    mem: MemoryResult,
    eff: EfficiencyParams,
    scratch: float = 0,
    empty_capacity: int = 0,
) -> int:
    """Concurrent sequences per replica, limited by the first stage to fill."""
    if spec and not spec.supports_context(seq):
        return 0
    if m.hybrid_moe:
        caches = hybrid_stage_cache_bytes(m, seq, prec, pp, tp, spec)
        weights = hybrid_stage_weights(m, tp, pp, prec, spec)
        return min(
            int(
                (mem.requested - mem.profiled_non_kv - weight)
                * (1 - eff.kv_slack)
                / (cache + scratch)
            )
            for weight, cache in zip(weights, caches)
            if cache + scratch > 0
        )
    cache = per_replica_kv_cache_bytes(m, seq, prec, pp, tp, spec_tokens=spec.k if spec else 0)
    if spec:
        cache += draft_cache_bytes(spec, seq, pp, tp, cache)
    capacity = int(mem.kv_budget / (cache + scratch)) if cache + scratch > 0 else empty_capacity
    return min(capacity, recipe.streams) if (recipe := m.tensorfold) else capacity


def resident_weights_per_gpu(
    m: Model, tp: int, pp: int, prec: str, spec: Optional[SpecRuntime] = None
) -> float:
    """Target and any active drafter on the busiest stage, per tensor rank."""
    if m.hybrid_moe:
        return max(hybrid_stage_weights(m, tp, pp, prec, spec))
    resident = peak_stage_weight_bytes(m, prec, pp)
    if spec is not None:
        # A small companion cannot be spread across more stages than it
        # has layers. Assume balanced, whole-layer placement for extra bytes.
        state = spec.profile.draft_recurrent
        layers = max(1, spec.profile.draft_layers + (state.layers if state else 0))
        resident += spec.additional_weight_bytes * math.ceil(layers / pp) / layers
    return resident / tp


def compute_memory(
    m: Model,
    tp: int,
    pp: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
    spec: Optional[SpecRuntime] = None,
) -> Optional[MemoryResult]:
    if not pp_supported(m, pp) or not tp_supported(m, tp):
        return None
    if resolve_execution(g, m, prec).status == "unsupported":
        return None
    requested = g.mem * mu
    weights = resident_weights_per_gpu(m, tp, pp, prec, spec)
    profiled_non_kv = profiled_non_kv_bytes(tp, profiled_non_kv_gb)
    available = requested - profiled_non_kv
    if available <= 0 or weights > available:
        return None
    kv_reserved = available - weights
    kv_budget = kv_reserved * (1 - eff.kv_slack)
    if recipe := m.tensorfold:
        # The full pool must load even for one short request. Apply the
        # scenario's safety margin to available space before capping capacity.
        if kv_reserved < recipe.pool_bytes:
            return None
        kv_reserved = recipe.pool_bytes
        kv_budget = min(kv_budget, kv_reserved)
    if m.hybrid_moe:
        kv_per_token = max(hybrid_stage_cache_bytes(m, 1, prec, pp, tp, spec, tokens_only=True))
    else:
        kv_per_token = per_replica_token_kv_cache_bytes(m, 1.0, prec, pp, tp)
        if spec:
            kv_per_token += draft_cache_bytes(spec, 1, pp, tp, kv_per_token) - draft_state_bytes(
                spec, pp, tp
            )
    return MemoryResult(
        requested=requested,
        weights=weights,
        profiled_non_kv=profiled_non_kv,
        kv_reserved=kv_reserved,
        kv_budget=kv_budget,
        kv_per_token=kv_per_token,
    )
