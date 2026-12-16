"""Engine inference decision."""

from __future__ import annotations

import math
from dataclasses import dataclass

from data import (
    GPU,
    Model,
)
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _prefill_attention_work
from engine.inference.communication import communication_breakdown
from engine.inference.execution import model_gpu_flops
from engine.inference.geometry import _pp_peak_fraction, linear_attention_state_bytes
from engine.inference.memory import compute_memory
from engine.inference.overheads import _active_weight_bytes, fixed_paged_oh


@dataclass(frozen=True)
class DecisionResult:
    rps: float
    decisions_per_second: float
    input_tps: float
    service_time: float
    max_batch: int
    input_tokens: int
    questions_per_request: int
    options_per_question: int
    output_tokens: int = 0


def compute_decision(
    m: Model,
    strat: tuple[int, int, int],
    bs: int,
    seq_len: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
    *,
    questions_per_request: int = 1,
    options_per_question: int = 4,
    task_primitive: str = "choice",
) -> DecisionResult | None:
    """One forward pass over the complete formatted input; never a decode loop.

    Uses the existing prefill roofline and communication model. The work buffer
    conservatively holds four BF16 activation planes plus FP32 linear recurrent state
    per request on each rank. Fused attention is assumed (no materialized S²
    scores). This is a capacity proxy requiring runtime calibration, not a vendor
    benchmark. Multimodal encoder execution, tokenization and CPU heads are not
    timed. No prefix-cache savings or speculative decoding are credited.
    """
    profile = m.decision_profile
    if (
        profile is None
        or task_primitive not in profile.task_primitives
        or (task_primitive == "span_extraction" and questions_per_request > 128)
        or not 0 < seq_len <= profile.max_sequence_length
        or bs < 1
        or questions_per_request < 1
        or options_per_question < 2
    ):
        return None
    if options_per_question < profile.min_options or (
        profile.max_options and options_per_question > profile.max_options
    ):
        return None
    tp, pp, dp = strat
    if min(tp, pp, dp) < 1:
        return None
    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff)
    if mem is None:
        return None
    scratch = (
        4 * seq_len * max(m.hidden_size, m.num_heads * m.head_dim) * 2
        + 2 * linear_attention_state_bytes(m, "bf16")
        + 4
        * questions_per_request
        * (seq_len * 128 if task_primitive == "span_extraction" else options_per_question)
    )
    max_per_replica = max(0, int(mem.kv_budget / scratch))
    batch_per_replica = math.ceil(bs / dp)
    if batch_per_replica > max_per_replica:
        return None
    fraction = _pp_peak_fraction(m, pp)
    ffn = 2 * m.active_params * batch_per_replica * seq_len * fraction
    attention = _prefill_attention_work(
        m, batch_per_replica, seq_len, pp, causal=profile.causal_attention
    )
    compute_s = (ffn + attention) / (model_gpu_flops(g, m, prec) * tp * eff.comp_eff)
    weight_s = (_active_weight_bytes(m, prec) * fraction / tp) / (g.effective_bw * eff.bw_eff)
    output_s = (
        4
        * questions_per_request
        * options_per_question
        * batch_per_replica
        / (g.effective_bw * eff.bw_eff)
    )
    comm = communication_breakdown(m, tp, pp, batch_per_replica * seq_len, seq_len, g, eff)
    forwards = (
        questions_per_request
        if profile.forward_per_question and task_primitive != "span_extraction"
        else 1
    )
    seconds = (forwards * (max(compute_s, weight_s) + comm.total) + output_s) * (
        1 + eff.overhead * 1.2 + fixed_paged_oh(seq_len, eff, 0.20)
    )
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    rps = bs / seconds
    return DecisionResult(
        rps,
        rps * questions_per_request,
        rps * seq_len,
        seconds,
        max_per_replica * dp,
        seq_len,
        questions_per_request,
        options_per_question,
    )
