"""Per-rank performance estimates for profiled hybrid MoE decoders."""

from __future__ import annotations

import math

from data import GPU, Model
from data.hybrid_moe import HybridWeights
from data.specs import MXFP4_WEIGHT_BPP
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _causal_attention_pairs
from engine.inference.communication import hybrid_tp_seconds, link_cost
from engine.inference.execution import gpu_flops, resolve_execution
from engine.inference.memory import draft_cache_bytes
from engine.inference.speculation import SpecRuntime


def expected_experts(total: int, selected: int, positions: int) -> float:
    """Distinct experts touched in one pass under independent top-k routing.

    Each position samples without replacement. Across positions an expert is
    missed with probability (1 - selected / total) ** positions. A uniform
    prior tends to overstate traffic when tokens favor the same experts.
    """
    if positions <= 0 or selected <= 0:
        return 0.0
    if positions == 1 or selected >= total:
        return float(min(selected, total))
    return -total * math.expm1(positions * math.log1p(-selected / total))


def expert_reads(m: Model, positions: int, reuse: float) -> float:
    unique = expected_experts(m.moe_routed_experts, m.moe_active_experts, positions)
    return unique + (1 - reuse) * (positions * m.moe_active_experts - unique)


def weight_reads(
    m: Model,
    group: HybridWeights,
    prec: str,
    tp: int,
    positions: int,
    *,
    draft: bool = False,
    reuse: float = 1.0,
) -> float:
    """Allow rereads of repeated experts, one output matrix, one lookup per input."""
    profile = m.hybrid_moe
    assert profile
    fraction = expert_reads(m, positions, reuse) / m.moe_routed_experts
    bpp = m.conversion_bpp(prec)
    output = profile.vocab_size * m.hidden_size / tp
    norm = 0 if draft else m.hidden_size + profile.residual_streams
    return group.bytes(tp, bpp, fraction) + (output + norm + positions * m.hidden_size) * (bpp or 2)


def residual_work(m: Model, positions: int) -> tuple[float, float]:
    """BF16 bytes and FLOPs for fused wide reads/writes and shortcut reads.

    Count each residual stream once in and once out per sublayer, plus a
    separate read for each shortcut. Fusion and cache hits vary by runtime.
    """
    profile = m.hybrid_moe
    assert profile
    elements = positions * m.hidden_size * profile.residual_streams
    reads = m.layers + profile.routed_layers
    # Weighted read (multiply/add), retained write (two multiplies and add).
    return elements * (reads + m.layers) * 2, elements * (2 * reads + 3 * m.layers)


def target_seconds(
    m: Model,
    g: GPU,
    prec: str,
    tp: int,
    eff: EfficiencyParams,
    positions: int,
    logits: int,
    attention_flops: float,
    cache_bytes: float,
) -> float:
    """Whole traversal on one tensor rank, excluding collectives.

    Routed work may overlap the mixer only on explicitly configured runtimes.
    Bound that saving by the aggregate memory/compute roofline. Both branches
    consume the same device resources even when issued on separate streams.
    """
    topology = m.hybrid_moe
    assert topology
    layers = topology.stages(1)[0]
    bf, fp, routed = layers.matrices(tp, m.moe_active_experts / m.moe_routed_experts)
    head = topology.vocab_size * m.hidden_size / tp
    path = resolve_execution(g, m, prec).path
    bpp = m.conversion_bpp(prec)
    bf_rate = fp_rate = routed_rate = g.bf16
    if bpp is None:
        fp_rate = g.fp8
        if path != "w4a16":
            routed_rate = gpu_flops(g, prec)
    elif path not in {"expanded", "w4a16"}:
        bf_rate = fp_rate = routed_rate = gpu_flops(g, prec)

    residual_bytes, residual_flops = residual_work(m, positions)
    total_bytes = (
        weight_reads(m, layers, prec, tp, positions, reuse=eff.expert_reuse)
        + cache_bytes
        + residual_bytes
    )
    n = expert_reads(m, positions, eff.expert_reuse)
    routed_bytes = layers.experts * (n / m.moe_routed_experts) / tp * (bpp or MXFP4_WEIGHT_BPP)
    bandwidth = g.effective_bw * eff.bw_eff
    routed_mem = routed_bytes / bandwidth
    other_mem = (total_bytes - routed_bytes) / bandwidth
    routed_compute = 2 * positions * routed / routed_rate / eff.comp_eff
    # Convolution weights are in the sharded auxiliary tensors. The tiny
    # decay parameters are included in this convolution work estimate.
    other_compute = (
        2 * positions * (bf / bf_rate + fp / fp_rate)
        + 2 * logits * head / bf_rate
        + (attention_flops + residual_flops + 2 * positions * layers.auxiliary / tp) / g.bf16
    ) / eff.comp_eff
    route = max(routed_mem, routed_compute)
    mixer = max(other_mem, other_compute)
    return max(
        routed_mem + other_mem,
        routed_compute + other_compute,
        route + mixer - eff.shortcut_overlap * min(route, mixer),
    )


def draft_seconds(
    m: Model,
    g: GPU,
    prec: str,
    tp: int,
    eff: EfficiencyParams,
    spec: SpecRuntime,
    batch: int,
    length: float,
    positions: int,
    *,
    prefill: bool,
) -> float:
    """One sequential MTP pass, including the first catch-up/prompt forward.

    The first pass consumes target hidden states for the whole prompt or
    verification window. Only one row per request needs a draft logit. Each
    remaining pass advances a single position. Draft compute uses BF16.
    """
    profile = m.hybrid_moe
    assert profile
    tokens = batch * positions
    weights = weight_reads(m, profile.draft, prec, tp, tokens, draft=True, reuse=eff.expert_reuse)
    reads = 0.0
    if prefill:
        prefix = max(length - positions, 0)
        if prefix:
            reads = batch * draft_cache_bytes(spec, prefix, 1, tp, 0, read=True)
        pairs = _causal_attention_pairs(length, m.sparse_attention_top_k) - _causal_attention_pairs(
            prefix, m.sparse_attention_top_k
        )
        index_pairs = _causal_attention_pairs(length, 0) - _causal_attention_pairs(prefix, 0)
    else:
        pairs = positions * min(length, m.sparse_attention_top_k)
        index_pairs = positions * length
        reads = tokens * draft_cache_bytes(spec, length, 1, tp, 0, read=True)
    attention = batch * (
        4 * pairs * m.num_heads * m.head_dim / tp
        + 2 * index_pairs * m.sparse_indexer_heads * m.sparse_indexer_head_dim
    )
    linear = sum(profile.draft.matrices(tp, m.moe_active_experts / m.moe_routed_experts))
    logits = batch * profile.vocab_size * m.hidden_size / tp
    compute = (2 * (linear * tokens + logits) + attention) / (g.bf16 * eff.comp_eff)
    memory = (weights + reads) / (g.effective_bw * eff.bw_eff)
    bandwidth, startup, overlap = link_cost(g, tp > g.node_size, eff, tp=tp)
    comm = hybrid_tp_seconds(m, g, tp, tokens, bandwidth, overlap, draft=True, startup=startup)
    return max(memory, compute) + comm
