"""Engine inference prefill."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    GPU,
    Model,
)
from domain.efficiency import EfficiencyParams
from engine.inference.attention import (
    _prefill_attention_work,
    _sparse_indexer_work,
    context_supported,
)
from engine.inference.communication import communication_breakdown
from engine.inference.constants import UNBOUNDED_BATCH
from engine.inference.execution import operator_compute_seconds
from engine.inference.geometry import (
    _pp_bubble_multiplier,
    _pp_peak_fraction,
    attention_residual_scratch_bytes,
    prefill_parameter_tokens,
)
from engine.inference.hybrid import draft_seconds, target_seconds
from engine.inference.memory import compute_memory, draft_flops, sequence_capacity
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
) -> Optional[PrefillResult]:
    # ``seq_len`` is the compute length (after the prefix-cache miss).  The
    # full prompt — cached prefix included — still has to be resident, so
    # callers that model prefix hits pass the untouched prompt length in
    # ``kv_residency_seq_len`` for the memory fit.
    kv_residency_seq_len = max(int(kv_residency_seq_len or 0), 0)
    if not context_supported(m, max(int(seq_len), kv_residency_seq_len)):
        return None
    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff, spec)
    if mem is None:
        return None

    # Prefix-cache hits remove compute but not residency.  Sharing of one
    # cached prefix across concurrent sequences is not simulated, so KV is
    # charged at the full prompt length per sequence: the conservative bound.
    kv_len = max(int(seq_len), kv_residency_seq_len)
    # AttnRes scratch only applies to tokens actually processed.
    scratch = attention_residual_scratch_bytes(m, seq_len, prec, pp, tp)
    max_per_replica = sequence_capacity(
        m,
        kv_len,
        prec,
        pp,
        tp,
        spec,
        mem,
        eff,
        scratch,
        empty_capacity=UNBOUNDED_BATCH if kv_len <= 0 else 0,
    )
    if seq_len <= 0:
        return PrefillResult(
            tps=0, service_time=0.0, rps=float(UNBOUNDED_BATCH), max_batch=max_per_replica * dp
        )

    pr = math.ceil(bs / dp)
    if pr > max_per_replica:
        return None

    pp_fraction = _pp_peak_fraction(m, pp)
    draft_time = 0.0
    if m.hybrid_moe:
        # Cached prefix queries are skipped. Suffix queries still see the
        # prefix. All ranks scan the index, while only Q heads are sharded.
        prefix = kv_len - seq_len
        att = _prefill_attention_work(m, pr, kv_len, 1) - _prefill_attention_work(m, pr, prefix, 1)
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
            0,
        )
        if spec and spec.profile.weights_in_target:
            draft_time = draft_seconds(m, g, prec, tp, eff, spec, pr, kv_len, seq_len, prefill=True)
    else:
        ffn = 2 * pr * prefill_parameter_tokens(m, seq_len, pp)
        independent_draft_ct = 0.0
        if spec is not None and spec.profile.method not in ("mtp", "ngram"):
            # Attached drafters (EAGLE-3, DFlash, DSpark, draft models) run their
            # own prompt forward to seed drafter KV and hidden states.  MTP reuses
            # the target's final hidden state and n-gram drafting has no weights,
            # so neither pays a prompt-length drafter pass.
            draft_work = 2 * spec.draft_active_params * pr * seq_len * pp_fraction
            if getattr(spec.profile, "draft_compute_precision", ""):
                independent_draft_ct = draft_work / (
                    draft_flops(g, m, prec, spec) * tp * eff.comp_eff
                )
            else:
                ffn += draft_work
        att = _prefill_attention_work(m, pr, seq_len, pp)
        ct = operator_compute_seconds(g, m, prec, ffn, att, "prefill") / (tp * eff.comp_eff)

        ct += independent_draft_ct

        aw = _active_weight_bytes(m, prec, "prefill")
        aw += m.conditional_memory_lookup_bytes_per_token * pr * seq_len
        if spec is not None:
            # Drafter weights are resident whenever speculation is on, and are
            # read at least once per prefill forward.
            aw += spec.draft_weight_bytes
        mt = (aw * pp_fraction / tp) / (g.effective_bw * eff.bw_eff)
        target_time = max(ct, mt)

    comm = communication_breakdown(m, tp, pp, pr * seq_len, seq_len, g, eff)
    base = target_time * _pp_bubble_multiplier(pp, pr) + draft_time
    t = (base + comm.total) * (1 + eff.overhead * 1.3 + fixed_paged_oh(seq_len, eff, 0.35))
    t *= _moe_tail_multiplier(m, eff)
    rps = bs / t if t > 0 else 0.0
    return PrefillResult(
        tps=round(rps * seq_len),
        service_time=t,
        rps=rps,
        max_batch=max_per_replica * dp,
    )
