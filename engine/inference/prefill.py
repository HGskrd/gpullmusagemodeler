"""Engine inference prefill."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    GPU,
    Model,
)
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _prefill_attention_work, context_supported
from engine.inference.communication import communication_breakdown
from engine.inference.constants import UNBOUNDED_BATCH
from engine.inference.execution import operator_compute_seconds
from engine.inference.geometry import (
    _pp_bubble_multiplier,
    _pp_peak_fraction,
    attention_residual_scratch_bytes,
    per_replica_kv_cache_bytes,
    prefill_parameter_tokens,
)
from engine.inference.memory import compute_memory, draft_cache_bytes, draft_flops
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
    seq_kv = per_replica_kv_cache_bytes(m, kv_len, prec, pp, tp)
    if spec is not None:
        # Reserve the drafter's prompt/hidden-state cache consistently with
        # decode capacity. Some attached drafters reuse target hidden states;
        # the profile overhead is the catalog's measured/estimated aggregate.
        seq_kv += draft_cache_bytes(spec, kv_len, pp, tp, seq_kv)
    # AttnRes activations are temporary rather than KV, but they scale with
    # batch×sequence and therefore must participate in the prefill fit check.
    # They are only allocated for the tokens actually (re-)prefilled.
    per_sequence_memory = seq_kv + attention_residual_scratch_bytes(m, seq_len, prec, pp, tp)
    if per_sequence_memory > 0:
        max_per_replica = int(mem.kv_budget / per_sequence_memory)
    elif kv_len <= 0:
        # A 100% prefix hit with nothing resident removes prefill work. Use the
        # planner's finite sentinel instead of infinity so charts/JSON remain
        # numerically well-defined.
        max_per_replica = UNBOUNDED_BATCH
    else:
        max_per_replica = 0
    if seq_len <= 0:
        return PrefillResult(
            tps=0, service_time=0.0, rps=float(UNBOUNDED_BATCH), max_batch=max_per_replica * dp
        )

    pr = math.ceil(bs / dp)
    if pr > max_per_replica:
        return None

    pp_fraction = _pp_peak_fraction(m, pp)
    ffn = 2 * pr * prefill_parameter_tokens(m, seq_len, pp)
    independent_draft_ct = 0.0
    if spec is not None and spec.profile.method not in ("mtp", "ngram"):
        # Attached drafters (EAGLE-3, DFlash, DSpark, draft models) run their
        # own prompt forward to seed drafter KV and hidden states.  MTP reuses
        # the target's final hidden state and n-gram drafting has no weights,
        # so neither pays a prompt-length drafter pass.
        draft_work = 2 * spec.draft_active_params * pr * seq_len * pp_fraction
        if getattr(spec.profile, "draft_compute_precision", ""):
            independent_draft_ct = draft_work / (draft_flops(g, m, prec, spec) * tp * eff.comp_eff)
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

    comm = communication_breakdown(m, tp, pp, pr * seq_len, seq_len, g, eff)
    base = max(ct, mt) * _pp_bubble_multiplier(pp, pr)
    t = (base + comm.total) * (1 + eff.overhead * 1.3 + fixed_paged_oh(seq_len, eff, 0.35))
    t *= _moe_tail_multiplier(m, eff)
    rps = bs / t if t > 0 else 0.0
    return PrefillResult(
        tps=round(rps * seq_len),
        service_time=t,
        rps=rps,
        max_batch=max_per_replica * dp,
    )
