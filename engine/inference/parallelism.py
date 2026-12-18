"""Engine inference parallelism."""

from __future__ import annotations

from data import (
    Model,
)
from data.text_geometry import MAMBA_MODELS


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


def pp_supported(m: Model, pp: int) -> bool:
    if (
        m.local_recipe
        or m.spark_recipe
        or (m.realtime_profile and m.realtime_profile.single_device)
    ):
        return pp == 1
    # vLLM 5d3e67d5 mistral_large4/nvidia/model.py:261-275 requires
    # every KV source on its consumer stage. Layer 71 reuses layer 35.
    if m.key == "mistral-large-4" and m.serving_runtime == "vllm" and pp > 1:
        return False
    return 1 <= pp <= m.pipeline_blocks


def tp_supported(m: Model, tp: int) -> bool:
    if m.local_recipe or (m.realtime_profile and m.realtime_profile.single_device):
        return tp == 1
    if recipe := m.spark_recipe:
        # The patched GLM three-rank partition supports uneven head counts.
        # Only the published rank layout gets this exception.
        return tp == recipe.tp
    if tp < 1 or m.num_heads % tp != 0:
        return False
    # The hidden-width quotient need not equal the query projection. Both
    # full and windowed projections must divide into whole executed heads.
    if m.attention_layer_count > m.local_attention_layers and m.attention_query_head_count % tp:
        return False
    if m.local_attention_layers and m.local_attention_head_count % tp:
        return False
    if m.linear_attention_layer_count:
        if m.linear_attention_head_count % tp:
            return False
        # Mamba can replicate its grouped B/C channels across ranks. Other
        # recurrent projections require head-aligned K as well as V shards.
        if m.key not in MAMBA_MODELS and m.linear_attention_k_head_count % tp:
            return False
    # MLA sharding constraints are model/runtime-specific. Be conservative until
    # we model them explicitly instead of allowing any TP because kv_heads == 1.
    if m.is_mla and not m.mla_tp_supported:
        return tp == 1
    if m.is_mla:
        # Absorbed MLA has a single joint latent, regardless of the expanded
        # projection's KV head count. No context parallelism is assumed.
        return True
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
    if m.is_mla:
        return tp
    return kv_duplication_groups_for_heads(m.kv_heads, tp)


def kv_shards(m: Model, tp: int) -> int:
    return 1 if m.is_mla else kv_shards_for_heads(m.kv_heads, tp)
