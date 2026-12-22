"""Engine inference prefill."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    GPU,
    Model,
)
from data.use_case_modalities import model_workload_kind
from domain.efficiency import EfficiencyParams
from engine.inference.attention import (
    _prefill_attention_work,
    _sparse_indexer_work,
    context_supported,
)
from engine.inference.communication import communication_breakdown
from engine.inference.constants import UNBOUNDED_BATCH
from engine.inference.drafting import draft_pass_seconds
from engine.inference.execution import operator_compute_seconds
from engine.inference.geometry import (
    _pp_peak_fraction,
    attention_residual_scratch_bytes,
    per_replica_recurrent_state_bytes,
    per_replica_token_kv_read_bytes,
    prefill_parameter_tokens,
)
from engine.inference.hybrid import draft_seconds, target_seconds
from engine.inference.memory import compute_memory, sequence_capacity
from engine.inference.overheads import _active_weight_bytes, _moe_tail_multiplier, fixed_paged_oh
from engine.inference.results import PrefillResult
from engine.inference.speculation import SpecRuntime


def compute_prefill(
    m: Model,
    tp: int,
    pp: int,
    bs: int,
    dp: int,
    seq_len: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
    spec: Optional[SpecRuntime] = None,
    kv_residency_seq_len: int = 0,
    *,
    reserve_output_tokens: int = 0,
) -> Optional[PrefillResult]:
    # ``seq_len`` is the compute length (after the prefix-cache miss).  The
    # full prompt — cached prefix included — still has to be resident, so
    # callers that model prefix hits pass the untouched prompt length in
    # ``kv_residency_seq_len`` for the memory fit.
    kv_residency_seq_len = max(int(kv_residency_seq_len or 0), 0)
    kv_len = max(int(seq_len), kv_residency_seq_len)
    reserve_output_tokens = max(0, reserve_output_tokens)
    if model_workload_kind(m) != "llm" or not context_supported(m, kv_len, reserve_output_tokens):
        return None
    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff, spec, dp=dp)
    if mem is None:
        return None

    # Prefix-cache hits remove compute but not residency.  Sharing of one
    # cached prefix across concurrent sequences is not simulated, so KV is
    # charged at the full prompt length per sequence: the conservative bound.
    # Standard prefix caching stores KV, not logits. Recompute the final
    # position even on a full hit (vLLM kv_cache_manager.py, 5d3e67d5).
    seq_len = max(seq_len, int(kv_len > 0))
    # AttnRes scratch only applies to tokens actually processed.
    scratch = attention_residual_scratch_bytes(m, seq_len, prec, pp, tp)
    max_per_replica = sequence_capacity(
        m,
        kv_len + reserve_output_tokens,
        prec,
        pp,
        tp,
        spec,
        mem,
        eff,
        scratch,
        empty_capacity=UNBOUNDED_BATCH if kv_len + reserve_output_tokens <= 0 else 0,
    )
    pr = math.ceil(bs / dp)
    if pr > max_per_replica:
        return None
    if seq_len <= 0:
        return PrefillResult(
            tps=0, service_time=0.0, rps=float(UNBOUNDED_BATCH), max_batch=max_per_replica * dp
        )

    # Use up to one microbatch per stage. Size the two possible groups
    # separately so an uneven final group pays for its own requests only.
    # A full traversal must precede steady-state pipeline throughput.
    groups = min(pp, max(1, pr))
    small, larger = divmod(pr, groups)
    total = peak = 0.0
    for size, count in ((small, groups - larger), (small + 1, larger)):
        if not count:
            continue
        stage, serial = _prefill_microbatch(m, tp, pp, size, seq_len, kv_len, g, prec, eff, spec)
        total += count * (stage + serial)
        peak = max(peak, stage)
    base = total + (pp - 1) * peak
    t = base * (1 + eff.overhead * 1.3 + fixed_paged_oh(kv_len, eff, 0.35))
    t *= _moe_tail_multiplier(m, eff)
    rps = bs / t if t > 0 else 0.0
    return PrefillResult(
        tps=round(rps * seq_len),
        service_time=t,
        rps=rps,
        max_batch=max_per_replica * dp,
    )


def _prefill_microbatch(
    m: Model,
    tp: int,
    pp: int,
    pr: int,
    seq_len: int,
    kv_len: int,
    g: GPU,
    prec: str,
    eff: EfficiencyParams,
    spec: SpecRuntime | None,
) -> tuple[float, float]:
    """Busiest stage interval and non-overlapped seconds per microbatch."""
    pp_fraction = _pp_peak_fraction(m, pp)
    draft_time = 0.0
    prefix = kv_len - seq_len
    # Charge one scan of cached keys/values and an initial state read per
    # sequence, assuming reuse across fresh queries within a fused pass.
    # Hybrid target_seconds times the full traversal, others one PP stage.
    prefix_bytes = 0.0
    if prefix:
        read_pp = 1 if m.hybrid_moe else pp
        prefix_bytes = pr * (
            per_replica_token_kv_read_bytes(m, prefix, prec, read_pp, tp)
            + per_replica_recurrent_state_bytes(m, prec, read_pp, tp)
        )
    if m.hybrid_moe:
        # Cached prefix queries are skipped. Suffix queries still see the
        # prefix. All ranks scan the index, while only Q heads are sharded.
        att = _prefill_attention_work(m, pr, seq_len, 1, cached_tokens=prefix)
        index = _sparse_indexer_work(m, pr, kv_len, prefill=True) - _sparse_indexer_work(
            m, pr, prefix, prefill=True
        )
        target_time = pp_fraction * target_seconds(
            m,
            g,
            prec,
            tp,
            eff,
            pr * seq_len,
            pr,
            (att - index) / tp + index,
            prefix_bytes,
        )
        if spec and spec.profile.weights_in_target:
            draft_time = draft_seconds(m, g, prec, tp, eff, spec, pr, kv_len, seq_len, prefill=True)
    else:
        ffn = 2 * pr * prefill_parameter_tokens(m, seq_len, pp)
        att = _prefill_attention_work(m, pr, seq_len, pp, cached_tokens=prefix, tp=tp)
        ct = operator_compute_seconds(g, m, prec, ffn, att, "prefill") / (tp * eff.comp_eff)

        aw = _active_weight_bytes(
            m, prec, "prefill", positions=pr * seq_len, reuse=eff.expert_reuse
        )
        aw += m.conditional_memory_lookup_bytes_per_token * pr * seq_len
        if spec is not None:
            draft_time = draft_pass_seconds(
                m, g, prec, tp, pp, eff, spec, pr, kv_len, seq_len, prefill=True
            )
        mt = (aw * pp_fraction / tp + prefix_bytes) / (g.effective_bw * eff.bw_eff)
        target_time = max(ct, mt)

    comm = communication_breakdown(m, tp, pp, pr * seq_len, kv_len, g, eff)
    return target_time + comm.dense_tp, comm.pp_boundary + draft_time
