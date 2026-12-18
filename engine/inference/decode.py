"""Engine inference decode."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

from data import (
    GPU,
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
    Model,
)
from domain.distributions import avg_dist
from domain.efficiency import EfficiencyParams
from engine.inference.attention import (
    _decode_attention_work,
    _sparse_indexer_work,
    context_supported,
)
from engine.inference.communication import communication_breakdown
from engine.inference.constants import (
    SPEC_AUTO_K_PROBE_CONCURRENCY,
    SPEC_DRAFT_LAUNCH_OVERHEAD_S,
    SPEC_MIN_BENEFICIAL_SPEEDUP,
    SPEC_REJECTION_SYNC_OVERHEAD_S,
    SPEC_SCHEDULER_OVERHEAD_S,
)
from engine.inference.execution import operator_compute_seconds
from engine.inference.geometry import (
    _pp_peak_fraction,
    per_replica_recurrent_state_bytes,
    per_replica_token_kv_read_bytes,
)
from engine.inference.hybrid import draft_seconds, target_seconds
from engine.inference.memory import (
    compute_memory,
    draft_cache_bytes,
    draft_flops,
    gdp_state_bytes,
    sequence_capacity,
)
from engine.inference.overheads import _active_weight_bytes, _moe_tail_multiplier, decode_paged_oh
from engine.inference.results import DecodeResult
from engine.inference.speculation import (
    SpecOptimization,
    SpecRuntime,
    resolve_spec_runtime,
    spec_finite_output_tau,
)


def _decode_step_time(
    m: Model,
    tp: int,
    pp: int,
    pr: int,
    g: GPU,
    prec: str,
    avg_seq: float,
    eff: EfficiencyParams,
    paged_oh: float = 0.0,
    extra_flops: float = 0.0,
    spec: Optional[SpecRuntime] = None,
) -> float:
    pp_fraction = _pp_peak_fraction(m, pp)
    stages = max(int(pp), 1)
    # A pipelined decode iteration splits the running batch so that every stage
    # holds a different microbatch in flight.  Batch-proportional work (KV
    # reads, activation FLOPs, collective payloads) is therefore charged per
    # microbatch and then once per stage by the traversal below, which nets out
    # to charging it once per iteration.  Stage-resident weights are read once
    # per stage regardless of microbatch size, so they are charged ``stages``
    # times -- that asymmetry is exactly why PP amortizes weights worse than TP
    # at equal GPU count, and it must survive this change.
    mb = max(1, math.ceil(pr / stages))
    # Some verifiers include a fresh anchor before the k proposed tokens.
    verify_positions = (
        (spec.k + getattr(spec.profile, "verify_anchor_positions", 0)) if spec is not None else 1
    )
    stage_extra_flops = max(extra_flops, 0.0) * mb / max(pr, 1)
    if m.hybrid_moe:
        # One initial GDP matrix read and one rollback checkpoint per position.
        # The convolution kernel reads and updates its extended history once.
        matrix, conv = gdp_state_bytes(m, prec, tp, spec.k if spec else 0)
        cache = mb * (
            (1 + verify_positions) * matrix
            + 2 * conv
            + verify_positions * per_replica_token_kv_read_bytes(m, avg_seq, prec, 1, tp)
        )
        index = _sparse_indexer_work(m, mb, avg_seq, prefill=False)
        attention = (_decode_attention_work(m, mb, avg_seq, 1) - index) / tp + index
        traversal = target_seconds(
            m,
            g,
            prec,
            tp,
            eff,
            mb * verify_positions,
            mb * verify_positions,
            attention * verify_positions + stage_extra_flops,
            cache,
        )
    else:
        aw = _active_weight_bytes(m, prec)
        wt = (aw * pp_fraction / tp) / (g.effective_bw * eff.bw_eff)
        base_token_kv_read_bytes = mb * per_replica_token_kv_read_bytes(m, avg_seq, prec, pp, tp)
        recurrent_state_bytes = mb * per_replica_recurrent_state_bytes(m, prec, pp, tp)
        # A fused recurrent kernel advances all verified positions from one initial
        # state, then persists one final state.  Charge one read + one write per block.
        # This is conservative for ReplaySSM-style buffered stores and, unlike the old
        # combined-KV path, does not multiply fixed recurrent state by speculative k.
        state_traffic_bytes = 2.0 * recurrent_state_bytes
        kv_traffic_bytes = base_token_kv_read_bytes * verify_positions + state_traffic_bytes
        kv_traffic_bytes += (
            m.conditional_memory_lookup_bytes_per_token * mb * verify_positions * pp_fraction / tp
        )
        kv_time = kv_traffic_bytes / (g.effective_bw * eff.bw_eff)
        bt = wt + kv_time

        wf = 2 * m.active_params * mb * pp_fraction * max(m.parameter_passes, 1.0)
        af = _decode_attention_work(m, mb, avg_seq, pp)
        # Verification reuses weights, but performs k positions of target work.
        multiplier = verify_positions if spec is not None else 1
        ct = operator_compute_seconds(
            g, m, prec, wf * multiplier, af * multiplier + stage_extra_flops
        ) / (tp * eff.comp_eff)
        traversal = max(bt, ct) * stages

    comm = communication_breakdown(m, tp, pp, mb * verify_positions, avg_seq, g, eff)
    # A decode iteration has a dependency barrier before these sequences can
    # request their next token, so one token's latency is the end-to-end
    # traversal of every pipeline stage.  ``_pp_bubble_multiplier`` is
    # deliberately not used here: ``pr`` is the number of sequences in one
    # continuous decode batch, not a count of independent microbatches, and
    # shrinking the fill/drain tax with concurrency would claim that every
    # user's autoregressive token latency improves when more users arrive.
    # Throughput remains ``pr / step``, so ``tps == pr / lat`` holds by
    # construction; the pipeline's aggregate gain enters through ``mb`` instead,
    # which keeps every stage busy with its own microbatch.
    #
    # ``_dense_tp_oh`` is already scaled to a single stage's layer count, so it
    # belongs inside the traversal.  PP boundary sends are counted once for the
    # whole trip (``stages - 1`` hops) and stay outside it.
    stage = traversal + comm.dense_tp * stages + comm.pp_boundary
    if spec is not None:
        if m.hybrid_moe and spec.profile.weights_in_target:
            # First catch the MTP cache up to the target, then take k-1
            # one-token steps. The shared logits head runs on each pass.
            stage += draft_seconds(
                m, g, prec, tp, eff, spec, mb, avg_seq, verify_positions, prefill=False
            )
            if spec.passes > 1:
                stage += (spec.passes - 1) * draft_seconds(
                    m, g, prec, tp, eff, spec, mb, avg_seq, 1, prefill=False
                )
        elif not m.hybrid_moe:
            # Without a tensor inventory, estimate draft collectives from
            # active parameter ratios. A parallel drafter processes the
            # entire proposed block per pass, an AR drafter one position.
            draft_positions = (spec.proposed_tokens or spec.k) if spec.profile.parallel_draft else 1
            draft_bt = (
                spec.draft_weight_bytes * pp_fraction / tp
                + mb
                * draft_cache_bytes(
                    spec,
                    avg_seq,
                    pp,
                    tp,
                    (base_token_kv_read_bytes + recurrent_state_bytes) / mb,
                    read=True,
                )
                * draft_positions
            ) / (g.effective_bw * eff.bw_eff)
            draft_ct = (2 * spec.draft_active_params * mb * pp_fraction * draft_positions) / (
                draft_flops(g, m, prec, spec) * tp * eff.comp_eff
            )
            stage += max(draft_bt, draft_ct) * stages * spec.passes
            draft_ratio = min(max(spec.draft_active_params / max(m.active_params, 1.0), 0.0), 1.0)
            # ``comm`` already carries k verification positions. Both an AR drafter
            # (k one-position passes) and a parallel drafter (one k-position pass)
            # communicate k draft positions in total, so do not multiply by passes.
            stage += comm.total * draft_ratio * (spec.proposed_tokens or spec.k) / verify_positions
        stage += getattr(spec.profile, "draft_extra_seconds", 0.0)
        stage += (
            SPEC_SCHEDULER_OVERHEAD_S
            + SPEC_REJECTION_SYNC_OVERHEAD_S
            + SPEC_DRAFT_LAUNCH_OVERHEAD_S * spec.passes
        )
    step = stage * (1 + eff.overhead + paged_oh)
    return step * _moe_tail_multiplier(m, eff)


def _compute_decode_core(
    m: Model,
    tp: int,
    pp: int,
    bs: int,
    dp: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    avg_in: float,
    avg_out: float,
    eff: EfficiencyParams,
    paged_oh: float = 0.0,
    extra_flops: float = 0.0,
    spec: Optional[SpecRuntime] = None,
) -> Optional[DecodeResult]:
    if m.is_decision_model or not context_supported(m, avg_in, avg_out):
        return None
    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff, spec)
    if mem is None:
        return None

    dp = max(int(dp), 1)
    output_tokens = max(int(round(avg_out)), 1)
    active_spec = spec
    if spec is not None:
        effective_k = min(spec.k, output_tokens - 1)
        if effective_k <= 0:
            active_spec = None
        else:
            active_spec = replace(
                spec,
                k=effective_k,
                tau=spec_finite_output_tau(
                    spec.alpha, effective_k, output_tokens, spec.prefix_survival
                ),
                proposed_tokens=getattr(spec.profile, "proposed_tokens", 0) or effective_k,
                prefix_survival=spec.prefix_survival[:effective_k],
                passes=1 if spec.profile.parallel_draft else effective_k,
            )
    active_replicas = min(max(int(bs), 0), dp)
    if active_replicas <= 0:
        return None
    base_load, extra_replicas = divmod(int(bs), active_replicas)
    replica_loads = [base_load + (1 if i < extra_replicas else 0) for i in range(active_replicas)]
    pr = max(replica_loads)
    # Steady-state continuous batching: a sequence's resident KV grows from
    # avg_in to avg_in + avg_out over its lifetime, so mean residency is
    # in + out/2 and slot counts are average-occupancy figures.  A fully
    # synchronized cohort would peak at in + out per sequence.
    avg_seq = avg_in + avg_out / 2.0
    # GDP rollback slots are allocated at the configured depth even if a
    # short output truncates the work performed in the last verification.
    max_slots = sequence_capacity(
        m, avg_seq, prec, pp, tp, spec if m.hybrid_moe else active_spec, mem, eff
    )
    if eff.sched_budget > 0:
        max_slots = min(max_slots, eff.sched_budget)
    if pr > max_slots:
        return None

    # Sum independently loaded replica throughput. For realtime audio, callers pass
    # per-request extra work so uneven replicas receive proportional encoder work.
    replica_cycles = [
        _decode_step_time(
            m, tp, pp, load, g, prec, avg_seq, eff, paged_oh, extra_flops * load, active_spec
        )
        for load in replica_loads
    ]
    tau = active_spec.tau if active_spec is not None else 1.0
    total_tps = sum(
        load * tau / cycle for load, cycle in zip(replica_loads, replica_cycles) if cycle > 0
    )
    slowest_cycle = max(replica_cycles)
    # step_ms/lat stay per-token: with spec, one cycle emits tau tokens.
    per_token = slowest_cycle / tau
    spec_speedup = 1.0
    if spec is not None:
        baseline_step = _decode_step_time(
            m, tp, pp, pr, g, prec, avg_seq, eff, paged_oh, extra_flops * pr
        )
        spec_speedup = baseline_step / per_token if per_token > 0 else 1.0
    return DecodeResult(
        tps=round(total_tps),
        per_user_tps=1 / per_token,
        lat=round(per_token * 1e5) / 100,
        step_ms=round(per_token * 1e5) / 100,
        max_slots=max_slots * dp,
        spec_tau=tau if spec is not None else 0.0,
        spec_speedup=round(spec_speedup * 100) / 100,
    )


def compute_decode(
    m: Model,
    tp: int,
    pp: int,
    bs: int,
    dp: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    in_dist: list[int],
    out_dist: list[int],
    eff: EfficiencyParams,
    spec: Optional[SpecRuntime] = None,
) -> Optional[DecodeResult]:
    avg_in = avg_dist(in_dist, INPUT_BUCKETS)
    avg_out = avg_dist(out_dist, OUTPUT_BUCKETS)
    return _compute_decode_core(
        m,
        tp,
        pp,
        bs,
        dp,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        avg_in,
        avg_out,
        eff,
        paged_oh=decode_paged_oh(in_dist, out_dist, eff),
        spec=spec,
    )


def optimize_spec_k(
    m: Model,
    method: str,
    alpha_override: float,
    prec: str,
    tp: int,
    pp: int,
    dp: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    in_dist: list[int],
    out_dist: list[int],
    eff: EfficiencyParams,
    probe_concurrency: int = SPEC_AUTO_K_PROBE_CONCURRENCY,
) -> SpecOptimization:
    """Select a fixed deployment k at a declared concurrency probe.

    Auto is a deployment decision, not a per-chart-point trick: the returned k
    is selected once and should be held across the workload curve. The search
    includes speculative decoding off, bounds k by both 32 and finite output
    length, and ignores candidates that do not fit the selected topology.
    """
    profile_runtime = resolve_spec_runtime(m, method, 1, alpha_override, prec)
    requested_probe = max(int(probe_concurrency), 1)
    if profile_runtime is None:
        return SpecOptimization(None, 0, 1.0, False, "method unavailable", requested_probe)

    output_tokens = max(int(round(avg_dist(out_dist, OUTPUT_BUCKETS))), 1)
    max_k = min(32, output_tokens - 1)
    if max_k < 1:
        return SpecOptimization(None, 0, 1.0, False, "output is too short for drafting", 1)

    # Discover capacity at one user first so an Auto @ 32 probe degrades to the
    # largest feasible declared operating point rather than failing wholesale.
    baseline_one = compute_decode(
        m,
        tp,
        pp,
        1,
        dp,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        in_dist,
        out_dist,
        eff,
    )
    if baseline_one is None or baseline_one.max_slots < 1:
        return SpecOptimization(None, 0, 1.0, False, "baseline topology is infeasible", 1)
    effective_probe = min(requested_probe, baseline_one.max_slots)
    baseline = compute_decode(
        m,
        tp,
        pp,
        effective_probe,
        dp,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        in_dist,
        out_dist,
        eff,
    )
    if baseline is None or baseline.tps <= 0:
        return SpecOptimization(
            None, 0, 1.0, False, "baseline probe is infeasible", effective_probe
        )

    best_runtime: Optional[SpecRuntime] = None
    best_speedup = 0.0
    profile_supported_ks = tuple(getattr(profile_runtime.profile, "supported_ks", ()))
    supported_ks = tuple(sorted({int(k) for k in profile_supported_ks if 1 <= int(k) <= max_k}))
    if profile_supported_ks and not supported_ks:
        return SpecOptimization(
            None,
            0,
            1.0,
            False,
            "no calibrated k fits the output length",
            effective_probe,
        )
    candidate_ks = supported_ks or tuple(range(1, max_k + 1))
    for k in candidate_ks:
        runtime = resolve_spec_runtime(m, method, k, alpha_override, prec)
        candidate = compute_decode(
            m,
            tp,
            pp,
            effective_probe,
            dp,
            g,
            mu,
            profiled_non_kv_gb,
            prec,
            in_dist,
            out_dist,
            eff,
            runtime,
        )
        if candidate is None:
            continue
        speedup = candidate.tps / baseline.tps
        if best_runtime is None or speedup > best_speedup:
            best_runtime = runtime
            best_speedup = speedup

    if best_runtime is None:
        return SpecOptimization(
            None, 0, 1.0, False, "no speculative k fits the topology", effective_probe
        )

    beneficial = best_speedup >= SPEC_MIN_BENEFICIAL_SPEEDUP
    selected = replace(
        best_runtime,
        auto_selected=True,
        probe_speedup=best_speedup,
    )
    reason = (
        f"best k at {effective_probe} users"
        if beneficial
        else f"spec off is faster at {effective_probe} users"
    )
    return SpecOptimization(
        selected,
        selected.k,
        best_speedup,
        beneficial,
        reason,
        effective_probe,
    )


def compute_decode_capacity(
    m: Model,
    tp: int,
    pp: int,
    dp: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    in_dist: list[int],
    out_dist: list[int],
    eff: EfficiencyParams,
    spec: Optional[SpecRuntime] = None,
) -> int:
    result = compute_decode(
        m, tp, pp, max(dp, 1), dp, g, mu, profiled_non_kv_gb, prec, in_dist, out_dist, eff, spec
    )
    return result.max_slots if result else 0
