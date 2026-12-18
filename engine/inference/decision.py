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
from engine.inference.forward import forward_scratch_bytes, forward_timing
from engine.inference.memory import compute_memory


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
    batch_interval: float = 0.0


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

    Service time includes the full traversal. RPS assumes a filled pipeline.
    The work buffer holds four BF16 activation planes plus linear recurrent state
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
    scratch = forward_scratch_bytes(m, seq_len) + 4 * questions_per_request * (
        seq_len * 128 if task_primitive == "span_extraction" else options_per_question
    )
    max_per_replica = max(0, int(mem.kv_budget / scratch))
    batch_per_replica = math.ceil(bs / dp)
    if batch_per_replica > max_per_replica:
        return None
    attention = _prefill_attention_work(
        m, batch_per_replica, seq_len, 1, causal=profile.causal_attention
    )
    locate = task_primitive == "span_extraction"
    timing = forward_timing(
        m,
        tp,
        pp,
        batch_per_replica,
        seq_len,
        g,
        prec,
        eff,
        attention_flops=attention,
        output_bytes=4 * questions_per_request * options_per_question,
        forwards=questions_per_request if profile.forward_per_question and not locate else 1,
        locate=locate,
    )
    if not math.isfinite(timing.interval) or timing.interval <= 0:
        return None
    rps = bs / timing.interval
    return DecisionResult(
        rps,
        rps * questions_per_request,
        rps * seq_len,
        timing.service_time,
        max_per_replica * dp,
        seq_len,
        questions_per_request,
        options_per_question,
        batch_interval=timing.interval,
    )
