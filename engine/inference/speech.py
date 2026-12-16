"""Engine inference speech."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from data import (
    GPU,
    Model,
)
from domain.efficiency import EfficiencyParams
from engine.inference.attention import (
    _decode_attention_work,
    _prefill_attention_work,
    _realtime_audio_encoder_work,
)
from engine.inference.communication import communication_breakdown
from engine.inference.constants import MAX_REALTIME_USERS
from engine.inference.decode import _compute_decode_core
from engine.inference.execution import operator_compute_seconds
from engine.inference.geometry import _pp_peak_fraction, kv_cache_bytes_for_sequence
from engine.inference.memory import compute_memory
from engine.inference.overheads import _moe_tail_multiplier, fixed_paged_oh
from engine.inference.results import RealtimeCapacityResult


@dataclass(frozen=True)
class SpeechChunkWork:
    """One audio chunk's work; counts are global per request, before sharding."""

    encoder_flops: float
    prefill_flops: float
    decode_flops: float
    cross_attention_flops: float
    scratch_bytes: float
    weight_read_bytes: float


def speech_chunk_work(m: Model, prec: str) -> SpeechChunkWork:
    profile = m.realtime_profile
    if profile is None or profile.audio_chunk_seconds <= 0:
        raise ValueError("This model has no explicit speech chunk profile")
    duration = profile.audio_chunk_seconds
    frames = max(profile.audio_frame_rate * duration, 1.0)
    acoustic = max(profile.audio_embedding_rate * duration, 0.0)
    text = max(profile.tokens_per_second * duration, 1.0) if profile.decoder_params else 0.0
    encoder_params = max(profile.audio_encoder_params, 0.0)
    decoder_params = max(profile.decoder_params, 0.0)
    window = min(frames, profile.audio_attention_window or frames)
    encoder_width = profile.audio_attention_heads * profile.audio_attention_head_dim
    encoder = (
        2 * encoder_params * frames
        + 4 * profile.audio_attention_layers * encoder_width * frames * window
    ) * profile.audio_replay_factor
    if profile.audio_encoder_stages:
        frames = max(rate * duration for _, rate, _ in profile.audio_encoder_stages)
        encoder = (
            sum(
                2 * params * rate * duration
                + 4
                * layers
                * encoder_width
                * rate
                * duration
                * min(rate * duration, profile.audio_attention_window or rate * duration)
                for params, rate, layers in profile.audio_encoder_stages
            )
            * profile.audio_replay_factor
        )
    prefill = (
        2 * decoder_params * acoustic + _prefill_attention_work(m, 1, math.ceil(acoustic), 1)
    ) * profile.prefill_replay_factor
    decode = 2 * decoder_params * text + text * _decode_attention_work(m, 1, acoustic + text / 2, 1)
    cross = (
        4 * m.attention_layer_count * m.num_heads * m.head_dim * frames * text
        if profile.cross_attention
        else 0.0
    )
    # Four BF16 activation planes, final self-KV, and cached cross-attention K/V.
    # Keep work buffers unsharded as a conservative inference envelope.
    scratch = 8 * (frames * max(encoder_width, 1) + acoustic * m.hidden_size)
    scratch += kv_cache_bytes_for_sequence(m, acoustic + text, prec)
    if profile.cross_attention:
        scratch += (
            2
            * m.kv_layer_count
            * m.kv_heads
            * m.head_dim
            * frames
            * m.kv_cache_bytes_per_elem(prec)
        )
    decoder_share = min(decoder_params / max(m.total_params, 1.0), 1.0)
    weights = m.gpu_weight_bytes(prec)
    # Encoder rereads on accumulated-audio streaming; decoder weights once for
    # audio prefill and once per generated position. Batched sequences reuse them.
    reads = weights * (
        (1 - decoder_share) * profile.audio_replay_factor
        + decoder_share * ((profile.prefill_replay_factor if acoustic else 0) + text)
    )
    return SpeechChunkWork(encoder, prefill, decode, cross, scratch, reads)


def _compute_speech_chunk_capacity(
    m: Model,
    strat: tuple[int, int, int],
    users: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
) -> RealtimeCapacityResult | None:
    profile = m.realtime_profile
    assert profile is not None
    tp, pp, dp = strat
    if min(tp, pp, dp) < 1:
        return None
    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff)
    if mem is None:
        return None
    work = speech_chunk_work(m, prec)
    slots = int(mem.kv_budget / max(work.scratch_bytes, 1))
    batch = math.ceil(users / dp)
    if batch > slots:
        return None
    fraction = _pp_peak_fraction(m, pp)
    compute_s = (
        operator_compute_seconds(
            g,
            m,
            prec,
            batch * (work.encoder_flops + work.prefill_flops + work.decode_flops),
            batch * work.cross_attention_flops,
        )
        * fraction
        / (tp * eff.comp_eff)
    )
    bandwidth_s = work.weight_read_bytes * fraction / (tp * g.effective_bw * eff.bw_eff)
    positions = max(
        1,
        math.ceil(
            profile.audio_chunk_seconds * (profile.audio_embedding_rate + profile.tokens_per_second)
        ),
    )
    comm = communication_breakdown(m, tp, pp, batch * positions, positions, g, eff)
    service = (
        (max(compute_s, bandwidth_s) + comm.total)
        * (1 + eff.overhead * 1.2 + fixed_paged_oh(positions, eff, 0.20))
        * _moe_tail_multiplier(m, eff)
    )
    if not math.isfinite(service) or service <= 0:
        return None
    factor = profile.audio_chunk_seconds / service
    rate = profile.tokens_per_second
    return RealtimeCapacityResult(
        users=users,
        realtime_factor=round(factor, 3),
        per_user_tps=round(rate * factor, 2),
        total_tps=round(users * rate * factor),
        step_ms=round(1000 / max(rate * factor, 1e-9), 2),
        max_slots=slots * dp,
        required_tps=rate,
    )


def compute_realtime_capacity(
    m: Model,
    decode_strat: tuple[int, int, int],
    users: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
) -> Optional[RealtimeCapacityResult]:
    profile = getattr(m, "realtime_profile", None)
    if profile is None or users <= 0:
        return None
    if profile.audio_chunk_seconds > 0:
        return _compute_speech_chunk_capacity(
            m, decode_strat, users, g, mu, profiled_non_kv_gb, prec, eff
        )

    tp, pp, dp = decode_strat
    state_tokens = max(float(profile.state_tokens), 1.0)
    # Pass one user's incremental encoder work; the decode core scales it by
    # each unevenly loaded replica's actual user count.
    extra_flops = _realtime_audio_encoder_work(profile, 1, pp)
    result = _compute_decode_core(
        m,
        tp,
        pp,
        users,
        dp,
        g,
        mu,
        profiled_non_kv_gb,
        prec,
        state_tokens,
        0.0,
        eff,
        paged_oh=fixed_paged_oh(state_tokens, eff, 0.5),
        extra_flops=extra_flops,
    )
    if result is None:
        return None

    required_tps = max(float(profile.tokens_per_second), 1e-9)
    per_user_tps = result.tps / max(float(users), 1.0)
    realtime_factor = per_user_tps / required_tps
    return RealtimeCapacityResult(
        users=users,
        realtime_factor=round(realtime_factor * 1000) / 1000,
        per_user_tps=round(per_user_tps * 100) / 100,
        total_tps=result.tps,
        step_ms=result.step_ms,
        max_slots=result.max_slots,
        required_tps=required_tps,
    )


def compute_realtime_max_users(
    m: Model,
    decode_strat: tuple[int, int, int],
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    eff: EfficiencyParams,
) -> int:
    if getattr(m, "realtime_profile", None) is None:
        return 0

    best = 0
    high = 1
    while high <= MAX_REALTIME_USERS:
        result = compute_realtime_capacity(
            m, decode_strat, high, g, mu, profiled_non_kv_gb, prec, eff
        )
        if result is not None and result.realtime_factor >= 1.0:
            best = high
            high *= 2
            continue
        break

    if high > MAX_REALTIME_USERS:
        return MAX_REALTIME_USERS

    lo = best + 1
    hi = max(best, high - 1)
    while lo <= hi:
        mid = (lo + hi) // 2
        result = compute_realtime_capacity(
            m, decode_strat, mid, g, mu, profiled_non_kv_gb, prec, eff
        )
        if result is not None and result.realtime_factor >= 1.0:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
