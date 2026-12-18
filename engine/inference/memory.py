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
    per_replica_token_kv_cache_bytes,
)
from engine.inference.parallelism import kv_shards_for_heads, tp_supported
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


def draft_cache_bytes(
    spec: SpecRuntime, seq: float, pp: int, tp: int, target_bytes: float, *, read: bool = False
) -> float:
    """Per-GPU draft cache; explicit geometry is independent of target cache format.

    Layers are conservatively assigned to the busiest pipeline stage. KV heads
    replicate when tensor parallelism exceeds the draft's available KV shards.
    """
    p = spec.profile
    heads = getattr(p, "draft_kv_heads", 0)
    if not heads:
        return target_bytes * p.kv_overhead
    window = getattr(p, "draft_window", 0)
    length = max(min(seq, window) if window else seq, 0)
    top_k = p.draft_sparse_top_k
    kv_length = min(length, top_k) if read and top_k else length
    kv = 2 * heads * p.draft_head_dim * p.draft_kv_bytes * kv_length
    # Each rank scans all index keys, even when the main cache is sharded.
    index = p.draft_index_bytes_per_token * length
    return math.ceil(p.draft_layers / pp) * (kv / kv_shards_for_heads(heads, tp) + index)


def draft_flops(g: GPU, m: Model, prec: str, spec: SpecRuntime) -> float:
    draft_precision = getattr(spec.profile, "draft_compute_precision", "")
    return gpu_flops(g, draft_precision) if draft_precision else model_gpu_flops(g, m, prec)


def resident_weights_per_gpu(
    m: Model, tp: int, pp: int, prec: str, spec: Optional[SpecRuntime] = None
) -> float:
    """Target and any active drafter on the busiest stage, per tensor rank."""
    resident = peak_stage_weight_bytes(m, prec, pp)
    if spec is not None:
        resident += spec.additional_weight_bytes * _pp_peak_fraction(m, pp)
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
    if not 1 <= pp <= m.layers or not tp_supported(m, tp):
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
    return MemoryResult(
        requested=requested,
        weights=weights,
        profiled_non_kv=profiled_non_kv,
        kv_reserved=kv_reserved,
        kv_budget=kv_budget,
        kv_per_token=per_replica_token_kv_cache_bytes(m, 1.0, prec, pp, tp),
    )
