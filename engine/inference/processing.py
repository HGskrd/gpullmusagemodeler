"""Engine inference processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from data import (
    GPU,
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
    Model,
)
from data.use_case_modalities import model_workload_kind
from domain.distributions import avg_dist
from domain.efficiency import EfficiencyParams
from engine.inference.attention import context_supported
from engine.inference.decode import _compute_decode_core, compute_decode
from engine.inference.overheads import effective_prefill_length, fixed_paged_oh
from engine.inference.prefill import compute_prefill
from engine.inference.results import DataResult, DecodeResult, PrefillResult, UserExperienceResult
from engine.inference.speculation import SpecRuntime


@dataclass
class DataPhases:
    """Scratch space for one fixed deployment, runtime and efficiency configuration."""

    prefill: dict[tuple[int, int, int], Optional[PrefillResult]]
    decode: dict[tuple[int, int, int], Optional[DecodeResult]]


def _data_phases(
    m: Model,
    prefill_strat: tuple[int, int, int],
    decode_strat: tuple[int, int, int],
    bs: int,
    in_len: int,
    out_len: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    prefix_hit_rate: float,
    prefill_eff: EfficiencyParams,
    decode_eff: EfficiencyParams,
    spec: Optional[SpecRuntime],
    phases: Optional[DataPhases],
) -> Optional[tuple[PrefillResult, DecodeResult]]:
    if model_workload_kind(m) != "llm" or not context_supported(m, in_len, out_len):
        return None
    # One assignment owns one GPU pool and one memory reservation. Independent P/D
    # layouts would require two explicitly allocated pools; accepting them here would
    # count the same GPUs and VRAM twice.
    if prefill_strat != decode_strat:
        return None
    prefill_tp, prefill_pp, prefill_dp = prefill_strat
    decode_tp, decode_pp, decode_dp = decode_strat
    pf_in = effective_prefill_length(in_len, prefix_hit_rate)
    key = (bs, in_len, pf_in)
    if phases is not None and key in phases.prefill:
        pf = phases.prefill[key]
    else:
        pf = compute_prefill(
            m,
            prefill_tp,
            prefill_pp,
            bs,
            prefill_dp,
            pf_in,
            g,
            mu,
            profiled_non_kv_gb,
            prec,
            prefill_eff,
            spec,
            kv_residency_seq_len=in_len,
        )
        if phases is not None:
            phases.prefill[key] = pf
    if pf is None:
        return None

    key = (bs, in_len, out_len)
    if phases is not None and key in phases.decode:
        dec = phases.decode[key]
    else:
        dec = _compute_decode_core(
            m,
            decode_tp,
            decode_pp,
            bs,
            decode_dp,
            g,
            mu,
            profiled_non_kv_gb,
            prec,
            in_len,
            out_len,
            decode_eff,
            paged_oh=fixed_paged_oh(in_len + out_len / 2.0, decode_eff),
            spec=spec,
        )
        if phases is not None:
            phases.decode[key] = dec
    if dec is None:
        return None

    return pf, dec


def _cycle_seconds(
    prefill: float, decode: float, prefill_eff: EfficiencyParams, decode_eff: EfficiencyParams
) -> float:
    interference = min(max(max(prefill_eff.pd_interference, decode_eff.pd_interference), 0.0), 1.0)
    overlap_time = max(prefill, decode)
    return overlap_time + ((prefill + decode) - overlap_time) * interference


def sustained_output(
    m: Model,
    layout: tuple[int, int, int],
    users: int,
    in_len: int,
    out_len: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    prefix_hit_rate: float,
    prefill_eff: EfficiencyParams,
    decode_eff: EfficiencyParams,
    spec: Optional[SpecRuntime],
) -> Optional[DecodeResult]:
    """Output per user over repeated request cycles, at the busiest replica's pace."""
    pair = _data_phases(
        m,
        layout,
        layout,
        users,
        in_len,
        out_len,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        prefix_hit_rate,
        prefill_eff,
        decode_eff,
        spec,
        None,
    )
    if pair is None or out_len <= 0:
        return None
    pf, dec = pair
    seconds = _cycle_seconds(pf.service_time, out_len * dec.step_ms / 1000, prefill_eff, decode_eff)
    rate = out_len / seconds
    return DecodeResult(
        tps=round(users * rate),
        lat=1000 / rate,
        step_ms=1000 / rate,
        max_slots=min(pf.max_batch, dec.max_slots),
        per_user_tps=rate,
        spec_tau=dec.spec_tau,
    )


def compute_data(
    m: Model,
    prefill_strat: tuple[int, int, int],
    decode_strat: tuple[int, int, int],
    bs: int,
    in_len: int,
    out_len: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    prefix_hit_rate: float,
    prefill_eff: EfficiencyParams,
    decode_eff: EfficiencyParams,
    spec: Optional[SpecRuntime] = None,
    *,
    phases: Optional[DataPhases] = None,
) -> Optional[DataResult]:
    pair = _data_phases(
        m,
        prefill_strat,
        decode_strat,
        bs,
        in_len,
        out_len,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        prefix_hit_rate,
        prefill_eff,
        decode_eff,
        spec,
        phases,
    )
    if pair is None:
        return None
    pf, dec = pair
    decode_time = out_len * dec.step_ms / 1000
    total_time = _cycle_seconds(pf.service_time, decode_time, prefill_eff, decode_eff)
    rps = bs / total_time if total_time > 0 else 0.0
    return DataResult(
        rps=rps,
        tps=round(rps * (in_len + out_len)),
        prefill_frac=pf.service_time / total_time if total_time > 0 else 0.0,
        ttft_ms=pf.service_time * 1000,
        step_ms=dec.step_ms,
    )


def compute_data_capacity(
    m: Model,
    prefill_strat: tuple[int, int, int],
    decode_strat: tuple[int, int, int],
    in_len: int,
    out_len: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    prefix_hit_rate: float,
    prefill_eff: EfficiencyParams,
    decode_eff: EfficiencyParams,
    spec: Optional[SpecRuntime] = None,
    *,
    phases: Optional[DataPhases] = None,
) -> int:
    bs = max(prefill_strat[2], 1)
    pair = _data_phases(
        m,
        prefill_strat,
        decode_strat,
        bs,
        in_len,
        out_len,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        prefix_hit_rate,
        prefill_eff,
        decode_eff,
        spec,
        phases,
    )
    if pair is None:
        return 0
    pf, dec = pair
    return min(pf.max_batch, dec.max_slots)


def compute_user_experience(
    m: Model,
    prefill_strat: tuple[int, int, int],
    decode_strat: tuple[int, int, int],
    bs: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    in_dist: list[int],
    out_dist: list[int],
    prefix_hit_rate: float,
    prefill_eff: EfficiencyParams,
    decode_eff: EfficiencyParams,
    spec: Optional[SpecRuntime] = None,
) -> Optional[UserExperienceResult]:
    if prefill_strat != decode_strat:
        return None
    decode_tp, decode_pp, decode_dp = decode_strat
    prefill_tp, prefill_pp, prefill_dp = prefill_strat
    dec = compute_decode(
        m,
        decode_tp,
        decode_pp,
        bs,
        decode_dp,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        in_dist,
        out_dist,
        decode_eff,
        spec,
    )
    if dec is None:
        return None

    avg_in = avg_dist(in_dist, INPUT_BUCKETS)
    avg_out = avg_dist(out_dist, OUTPUT_BUCKETS)
    pf_in = effective_prefill_length(avg_in, prefix_hit_rate)
    pf = compute_prefill(
        m,
        prefill_tp,
        prefill_pp,
        bs,
        prefill_dp,
        pf_in,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        prefill_eff,
        spec,
        kv_residency_seq_len=int(avg_in),
    )
    if pf is None:
        return None

    # The batch-prefill makespan is the last user's first token; users whose
    # prompt completes earlier see less.  Reporting the makespan keeps TTFT and
    # response time conservative (a p100 rather than a mean).
    ttft_ms = pf.service_time * 1000
    decode_time = avg_out * dec.step_ms / 1000
    response_s = (ttft_ms / 1000) + decode_time
    cycle_time = _cycle_seconds(pf.service_time, decode_time, prefill_eff, decode_eff)
    arrival_rps = bs / cycle_time if cycle_time > 0 else 0.0
    return UserExperienceResult(
        arrival_rps=arrival_rps,
        decode_step_ms=dec.step_ms,
        ttft_ms=ttft_ms,
        response_s=response_s,
        inflight=float(bs),
    )
