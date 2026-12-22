"""Engine inference overheads."""

from __future__ import annotations

import math

from data import (
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
    Model,
)
from domain.distributions import dist_share_leq, dist_stats
from domain.efficiency import EfficiencyParams


def _paged_kv_pressure(avg_seq: float, heterogeneity: float, short_share: float) -> float:
    avg_blocks = max(avg_seq / 16.0, 1.0)
    block_pressure = min(1.6, math.log2(avg_blocks + 1.0) / 6.0)
    mix_pressure = min(1.5, heterogeneity * (0.6 + short_share))
    return min(2.0, 0.45 + 0.35 * block_pressure + 0.35 * mix_pressure + 0.25 * short_share)


def decode_paged_oh(in_dist: list[int], out_dist: list[int], eff: EfficiencyParams) -> float:
    in_mean, in_std = dist_stats(in_dist, INPUT_BUCKETS)
    out_mean, out_std = dist_stats(out_dist, OUTPUT_BUCKETS)
    avg_seq = in_mean + out_mean / 2.0
    seq_std = math.sqrt(in_std**2 + (out_std / 2.0) ** 2)
    heterogeneity = min(1.5, seq_std / max(avg_seq, 1.0))
    short_share = 0.65 * dist_share_leq(in_dist, INPUT_BUCKETS, 1024)
    short_share += 0.35 * dist_share_leq(out_dist, OUTPUT_BUCKETS, 128)
    return eff.paged_oh * _paged_kv_pressure(avg_seq, heterogeneity, short_share)


def fixed_paged_oh(seq_len: float, eff: EfficiencyParams, scale: float = 1.0) -> float:
    short_share = 1.0 / (1.0 + (seq_len / 2048.0))
    return eff.paged_oh * scale * _paged_kv_pressure(seq_len, 0.0, short_share)


def effective_prefill_length(seq_len: int, prefix_hit_rate: float) -> int:
    hit_rate = min(max(prefix_hit_rate, 0.0), 1.0)
    miss_rate = 1.0 - hit_rate
    if seq_len <= 0:
        return 0
    return max(1, math.ceil(seq_len * miss_rate))


def _moe_tail_multiplier(m: Model, eff: EfficiencyParams) -> float:
    return eff.moe_imbalance if m.is_moe else 1.0


def _active_weight_bytes(
    m: Model, prec: str, phase: str = "decode", *, positions: int = 1, reuse: float = 1.0
) -> float:
    """Expected bytes read per forward, before TP/PP, for one microbatch.

    The first position reads its shared trunk and selected experts. Each
    previously untouched expert has probability (1 - k/E) of staying unused
    per additional position, under independent uniform routing. Use remaining
    GPU-resident bytes as a conservative proxy for the unselected pool.
    Offloaded tables and separately charged lookup tables never enter it.
    """
    active = m.active_weight_bytes(prec, phase)
    if m.is_moe and positions > 1 and not m.hybrid_moe:
        resident = m.gpu_weight_bytes(prec)
        if not m.conditional_memory_on_host:
            resident -= m.conditional_memory_weight_bytes
        remaining = max(resident - active, 0.0)
        profile = m.quantization_profile(prec)
        if (
            profile
            and profile.inactive_expert_bytes is not None
            and m.execution_backend != "expanded"
        ):
            remaining = min(remaining, profile.inactive_expert_bytes)
        if m.key == "qwen38-flash-next":
            # Qwen 3.8: the 51B N-gram table and prediction layers stay
            # resident, but only the 48 target layers route these matrices.
            inactive = (
                m.layers
                * (m.moe_routed_experts - m.moe_active_experts)
                * 3
                * m.hidden_size
                * m.moe_intermediate_dim
            )
            packed = {"bf16": 2.0, "fp8": 1 + 2 / 128**2, "nvfp4": 9 / 16, "mxfp4": 17 / 32}
            width = (
                2.0
                if m.execution_backend == "expanded"
                else packed.get(prec, m.weight_bytes_per_param(prec))
            )
            remaining = min(remaining, inactive * width)
        experts, top_k = m.moe_routed_experts, m.moe_active_experts
        if 0 < top_k < experts:
            coverage = -math.expm1((positions - 1) * math.log1p(-top_k / experts))
            # Heterogeneous widths and inactive towers can inflate the
            # resident proxy. Never exceed a separate read per position.
            distinct = min(remaining * coverage, (positions - 1) * active)
            # Infer only routed bytes from the inactive pool. Shared weights
            # are read once even when every repeated selection misses.
            routed = min(active, remaining * top_k / (experts - top_k))
            repeats = max(0.0, (positions - 1) * routed - distinct)
            active += distinct + (1 - reuse) * repeats
        elif experts == 0:
            # Heterogeneous/pruned routers lack one global E. A disjoint
            # read bound is safer than silently reusing one token's experts.
            # Once exhausted, use the active pass as an upper bound on
            # repeated routed bytes because per-layer expert sizes are unknown.
            subsequent = (positions - 1) * active
            distinct = min(remaining, subsequent)
            active += distinct + (1 - reuse) * (subsequent - distinct)
    return active * max(m.parameter_passes, 1.0)
