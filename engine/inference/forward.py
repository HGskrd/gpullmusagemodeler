"""Text-only, single-pass roofline for embeddings and decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from data import GPU, Model
from domain.efficiency import EfficiencyParams
from engine.inference.communication import communication_breakdown
from engine.inference.execution import operator_compute_seconds
from engine.inference.geometry import _pp_peak_fraction, linear_attention_state_bytes
from engine.inference.overheads import _active_weight_bytes, fixed_paged_oh


@dataclass(frozen=True)
class ForwardTiming:
    service_time: float  # isolated batch, seconds
    interval: float  # seconds between batches with independent work in flight


def forward_scratch_bytes(m: Model, seq_len: int) -> float:
    """Four BF16 activation planes per rank, independent of decode KV precision.

    Conservatively leave the working state unsharded. A legacy cache selection
    must not turn a forward-only recurrence into FP8 state.
    """
    width = max(m.hidden_size, m.attention_query_head_count * (m.global_head_dim or m.head_dim))
    scratch = 4 * seq_len * width * 2
    if not (m.linear_attention_layer_count or m.short_conv_state_elements):
        return scratch
    if m.recurrent_precision == "legacy":
        m = replace(m, recurrent_precision="fp32")
    return scratch + linear_attention_state_bytes(m, "bf16")


def forward_timing(
    m: Model,
    tp: int,
    pp: int,
    batch: int,
    seq: float,
    g: GPU,
    prec: str,
    eff: EfficiencyParams,
    *,
    attention_flops: float,
    output_bytes: float,
    forwards: int = 1,
    locate: bool = False,
) -> ForwardTiming:
    """Estimate one replica's traversal and filled-pipeline interval separately.

    Uniform per-block work is a proxy for the stage schedule. Every layer and
    TP collective is on the isolated critical path. Independent batches overlap
    layer work on different stages in steady state. Conservatively serialize
    boundary transfers, input gathers and final writes in both estimates.
    """
    profile = m.embedding_profile or m.decision_profile
    assert profile is not None
    tokens = batch * seq
    table = profile.vocab_size * m.hidden_size
    pooled = m.embedding_profile.pooled_projection_params if m.embedding_profile else 0
    active = profile.text_params or m.active_params
    adapter = m.decision_profile.locate_params if m.decision_profile and locate else 0
    # The input embedding is a gather, not a vocabulary-sized GEMM per token.
    # Average active storage width approximates mixed and converted artifacts.
    # Unclassified non-table parameters conservatively remain in the block work.
    block_params = active - table - pooled
    bpp = m.active_weight_bytes(prec, "prefill") / m.active_params
    adapter_bpp = bpp
    if m.decision_profile and m.decision_profile.locate_params and m.quantization_profile(prec):
        # Both published Locate releases have a BF16 backbone/readout and a
        # separate FP32 span adapter/head. A hypothetical cast applies to both.
        bpp, adapter_bpp = 2.0, 4.0
    bandwidth = g.effective_bw * eff.bw_eff
    lookup_s = tokens * m.hidden_size * bpp / (tp * bandwidth) if table else 0.0
    compute_s = operator_compute_seconds(
        g, m, prec, 2 * (block_params + adapter) * tokens, attention_flops, "prefill"
    ) / (tp * eff.comp_eff)
    read_bytes = block_params * bpp + adapter * adapter_bpp
    if m.is_moe:
        # Distinct tokens can route to different experts. The first selection
        # is already in block_params. Only add the other experts read here.
        read_bytes += _active_weight_bytes(
            m, prec, "prefill", positions=math.ceil(tokens), reuse=eff.expert_reuse
        ) - m.active_weight_bytes(prec, "prefill")
    read_s = read_bytes / (tp * bandwidth)
    comm = communication_breakdown(m, tp, pp, tokens, seq, g, eff)
    # communication_breakdown reports TP time for an average stage, and the
    # combined cost of all PP boundaries. Only layer work scales with stage size.
    traversal = max(compute_s, read_s) + comm.dense_tp * pp
    serial = lookup_s + comm.pp_boundary
    if pooled:
        serial += max(
            operator_compute_seconds(g, m, prec, 2 * pooled * batch, 0, "prefill")
            / (tp * eff.comp_eff),
            pooled * bpp / (tp * bandwidth),
        )
    output_s = batch * output_bytes / bandwidth
    overhead = 1 + eff.overhead * 1.2 + fixed_paged_oh(seq, eff, 0.20)

    def seconds(fraction: float) -> float:
        return (forwards * (traversal * fraction + serial) + output_s) * overhead

    return ForwardTiming(seconds(1.0), seconds(_pp_peak_fraction(m, pp)))
