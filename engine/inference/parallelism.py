"""Engine inference parallelism."""

from __future__ import annotations

from data import (
    Model,
)


def factors(n: int) -> list[int]:
    return [i for i in range(1, n + 1) if n > 0 and n % i == 0]


def factor_triples(n: int) -> list[tuple[int, int, int]]:
    triples = []
    for tp in factors(n):
        rem = n // tp
        for pp in factors(rem):
            triples.append((tp, pp, rem // pp))
    return triples


def strategy_label(tp: int, pp: int, dp: int) -> str:
    return f"TP{tp}xPP{pp}xDP{dp}"


def tp_supported(m: Model, tp: int) -> bool:
    if tp < 1 or m.num_heads % tp != 0:
        return False
    if m.hybrid_moe and (
        m.linear_attention_head_count % tp or m.linear_attention_k_head_count % tp
    ):
        # GDP decay and beta projections partition whole heads.
        return False
    # MLA sharding constraints are model/runtime-specific. Be conservative until
    # we model them explicitly instead of allowing any TP because kv_heads == 1.
    if m.is_mla and not m.mla_tp_supported:
        return tp == 1
    kv_head_counts = {max(1, m.kv_heads)}
    if m.global_kv_heads > 0:
        kv_head_counts.add(m.global_kv_heads)
    if m.local_attention_layers > 0:
        kv_head_counts.add(m.local_kv_head_count)
    return all(
        tp <= heads and heads % tp == 0 or tp > heads and tp % heads == 0
        for heads in kv_head_counts
    )


def kv_duplication_groups_for_heads(kv_heads: int, tp: int) -> int:
    kv_heads = max(1, kv_heads)
    if tp <= kv_heads:
        return 1
    return tp // kv_heads


def kv_shards_for_heads(kv_heads: int, tp: int) -> int:
    return max(1, tp // kv_duplication_groups_for_heads(kv_heads, tp))


def kv_duplication_groups(m: Model, tp: int) -> int:
    if not tp_supported(m, tp):
        return 1
    return kv_duplication_groups_for_heads(m.kv_heads, tp)


def kv_shards(m: Model, tp: int) -> int:
    return kv_shards_for_heads(m.kv_heads, tp)
