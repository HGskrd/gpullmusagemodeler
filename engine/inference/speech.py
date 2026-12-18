"""Per-stream speech state, work and sustained audio capacity."""

from __future__ import annotations

import math
from dataclasses import dataclass

from data import GPU, Model
from data.asr_artifacts import (
    JAIS_AWQ,
    JAIS_FP8,
    NEMO_DECODER_BYTES,
    NEMO_ENCODER_BYTES,
    NEMO_IQ4,
    NEMO_MAX_SECONDS,
    NEMO_POOL,
    NEMO_ROUTED_BYTES,
    NEMO_SEQUENCES,
    with_speech_recipe,
)
from data.model_class import RealtimeProfile
from data.text_geometry import LAYER_PATTERNS
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _decode_attention_work, _prefill_attention_work
from engine.inference.communication import communication_breakdown
from engine.inference.execution import operator_compute_seconds
from engine.inference.geometry import (
    _pp_peak_fraction,
    _stage_counts,
    per_replica_token_kv_cache_bytes,
    per_replica_token_kv_read_bytes,
    per_tp_linear_attention_state_bytes,
)
from engine.inference.hybrid import expected_experts
from engine.inference.memory import compute_memory, speech_pool_bytes
from engine.inference.overheads import _moe_tail_multiplier, fixed_paged_oh
from engine.inference.parallelism import kv_shards_for_heads
from engine.inference.results import RealtimeCapacityResult


@dataclass(frozen=True)
class _Phase:
    """Global FLOPs per stream, shared weight bytes per microbatch, state traffic per TP rank."""

    linear_flops: float
    attention_flops: float
    weight_bytes: float
    state_bytes: float
    positions: float
    passes: float = 1

    @property
    def flops(self) -> float:
        return self.linear_flops + self.attention_flops


@dataclass(frozen=True)
class SpeechChunkWork:
    """One clip or streaming update. Defaults describe one stream before sharding."""

    encoder: _Phase
    prefill: _Phase
    decode: _Phase
    cross_attention_flops: float
    cross_projection_flops: float
    activation_bytes: float
    encoder_cache_bytes: float
    convolution_bytes: float
    predictor_bytes: float
    decoder_cache_bytes: float
    cross_cache_bytes: float
    recurrent_bytes: float
    context_positions: int

    @property
    def encoder_flops(self) -> float:
        return self.encoder.flops - self.cross_projection_flops

    @property
    def prefill_flops(self) -> float:
        return self.prefill.flops

    @property
    def decode_flops(self) -> float:
        return self.decode.flops - self.cross_attention_flops

    @property
    def scratch_bytes(self) -> float:
        return (
            self.activation_bytes
            + self.encoder_cache_bytes
            + self.convolution_bytes
            + self.predictor_bytes
            + self.decoder_cache_bytes
            + self.cross_cache_bytes
            + self.recurrent_bytes
        )

    @property
    def weight_read_bytes(self) -> float:
        return self.encoder.weight_bytes + self.prefill.weight_bytes + self.decode.weight_bytes

    @property
    def state_traffic_bytes(self) -> float:
        return self.encoder.state_bytes + self.prefill.state_bytes + self.decode.state_bytes


def _decoder_read_params(m: Model, p: RealtimeProfile, positions: int) -> float:
    """One decoder pass. Shared weights plus expected union of routed experts.

    Infer the routed pool from total minus active parameters. This conservatively
    treats unclassified auxiliary tensors as part of the pool. Actual routing
    correlations, mixed precision by component and optional modules need profiling.
    """
    if not positions:
        return 0
    active = p.decoder_params
    total, selected = m.moe_routed_experts, m.moe_active_experts
    if not 0 < selected < total:
        return active
    inactive = max(m.total_params - p.audio_encoder_params - active, 0)
    distinct = expected_experts(total, selected, positions)
    return active + inactive * (distinct - selected) / (total - selected)


def _encoder_work(p: RealtimeProfile, duration: float, width: int) -> tuple[float, float, float]:
    """Subsampling stages execute at their own rates. Keep the largest BF16 workspace."""
    stages = p.audio_encoder_stages or (
        (p.audio_encoder_params, p.audio_frame_rate, p.audio_attention_layers),
    )
    linear = attention = workspace = 0.0
    for params, rate, layers in stages:
        frames = rate * duration
        if p.audio_frame_rate:
            frames += p.lookahead_frames * rate / p.audio_frame_rate
        window = p.encoder_cache_frames + frames
        if p.audio_attention_window:
            window = min(window, p.audio_attention_window)
        linear += 2 * params * frames
        attention += 4 * layers * width * frames * window
        # Four BF16 activation planes, conservatively replicated on every rank.
        workspace = max(workspace, 8 * frames * width)
    if p.diarization:
        params, layers, diar_width = p.diarization
        frames = duration * p.audio_frame_rate
        linear += 2 * params * frames
        attention += 4 * layers * diar_width * frames**2
        workspace += 8 * frames * diar_width
    return linear, attention, workspace


def _mamba_state(m: Model, p: RealtimeProfile, prec: str, tp: int, pp: int) -> tuple[float, float]:
    if not p.ssm_state_size:
        return 0, 0
    # Reserve the busiest stage's whole layers. The shared geometry helper
    # also accounts for the grouped B/C convolution on each TP rank.
    layers = m.linear_attention_layer_count
    pattern = LAYER_PATTERNS.get(m.key)
    peak = max(c[-1] for c in _stage_counts(pattern, pp)) if pattern else math.ceil(layers / pp)
    values = m.linear_attention_head_count * m.linear_attention_head_size / tp
    state = peak * values * p.ssm_state_size * m.recurrent_bytes_per_elem(prec)
    total = per_tp_linear_attention_state_bytes(m, prec, tp) * peak / layers
    return state, total - state


def speech_chunk_work(
    m: Model,
    prec: str,
    *,
    batch: int = 1,
    tp: int = 1,
    pp: int = 1,
    elapsed_seconds: float | None = None,
) -> SpeechChunkWork:
    """One update at a given session age, defaulting to peak accumulated work.

    Streaming wrappers resend the entire prefix and decode only new text and
    rollback. All costs grow monotonically with age, so the final update sets
    the deadline and memory bound. Each independent wrapper runs batch one.
    """
    m = with_speech_recipe(m, prec)
    p = m.realtime_profile
    if not p or p.audio_chunk_seconds <= 0 or min(batch, tp, pp) < 1:
        raise ValueError("A speech chunk profile and positive layout are required")
    duration = p.audio_chunk_seconds if elapsed_seconds is None else elapsed_seconds
    if not 0 < duration <= p.audio_chunk_seconds:
        raise ValueError("Invalid audio duration")
    period = p.update_seconds or duration
    if p.update_seconds:
        batch = 1
    frames = duration * p.audio_frame_rate
    acoustic = round(duration * p.audio_embedding_rate)
    transcript = max(0, round((duration - period) * p.tokens_per_second))
    rollback = min(p.rollback_tokens, transcript)
    prefix = acoustic + transcript - rollback
    outputs = (
        tuple(
            max(1, round(rate * period)) + rollback
            for rate in p.transcript_rates or (p.tokens_per_second,)
        )
        if p.decoder_params
        else (0,)
    )
    text = sum(outputs) / len(outputs)
    history = max(0, p.decoder_window - prefix - max(outputs))
    context = history + prefix + max(outputs)
    # A separately loaded tokenizer is resident once per copy. Its weights
    # do not change the bytes read by each main-model projection.
    main_weights = m.gpu_weight_bytes(prec) - p.tokenizer_resident_bytes
    bpp = main_weights / m.total_params
    artifact = m.quantization_profile(prec)
    if artifact is JAIS_AWQ or artifact is JAIS_FP8:
        bpp = (main_weights - 2 * p.audio_encoder_params) / p.decoder_params

    def decoder_bytes(positions: int) -> float:
        if artifact is NEMO_IQ4 and positions:
            # Only routed tensors scale with the union of selected experts.
            # Conservatively charge all other decoder bytes, including auxiliaries.
            fraction = (
                expected_experts(m.moe_routed_experts, m.moe_active_experts, positions)
                / m.moe_routed_experts
            )
            return NEMO_DECODER_BYTES - NEMO_ROUTED_BYTES * (1 - fraction)
        return bpp * _decoder_read_params(m, p, positions)

    kv_size = m.kv_cache_bytes_per_elem(prec)
    width = p.audio_attention_heads * p.audio_attention_head_dim or m.hidden_size
    enc_linear, enc_attention, workspace = _encoder_work(p, duration, width)
    workspace += 8 * prefix * m.hidden_size
    # Input-side caches and buffers are conservatively unsharded. One read
    # per new frame bounds reuse by a fused incremental attention kernel.
    enc_cache = 2 * p.audio_attention_layers * width * p.encoder_cache_frames * kv_size
    enc_conv = 2 * p.audio_attention_layers * width * p.encoder_conv_frames
    enc_reads = enc_cache * (frames + p.lookahead_frames) + 2 * enc_conv
    enc_reads += p.audio_codebooks * m.hidden_size * bpp * text
    enc_params = p.audio_encoder_params
    predictor = joint_flops = joint_weights = joint_reads = joint_steps = 0.0
    if p.transducer:
        t = p.transducer
        symbols = max(1, math.ceil(period * p.tokens_per_second))
        joint_steps = frames + symbols
        # Recurrent hidden and cell states, a joint hidden vector and logits.
        predictor = 2 * (2 * t.layers * t.hidden + t.hidden + t.vocabulary)
        joint_weights = (t.predictor_params * symbols + t.joint_params * joint_steps) * bpp
        joint_flops = 2 * (t.predictor_params * symbols + t.joint_params * joint_steps)
        joint_reads = 2 * predictor * joint_steps

    # Project cross-attention K,V once per new encoder position. Remove the
    # same projection matrices from per-token decoder work and weight reads.
    cross_params = cross_flops = cross_cache = cross_projection = cross_reads = 0.0
    if p.cross_attention:
        cross_frames = p.cross_cache_frames or frames
        kv_width = m.kv_heads * m.head_dim
        cross_params = 2 * m.attention_layer_count * kv_width * width
        cross_projection = 2 * cross_params * frames
        enc_params += cross_params
        enc_linear += cross_projection
        cross_flops = 4 * m.attention_layer_count * m.num_heads * m.head_dim * cross_frames * text
        per_layer = 2 * kv_width * cross_frames * kv_size / kv_shards_for_heads(m.kv_heads, tp)
        cross_cache = math.ceil(m.kv_layer_count / pp) * per_layer
        cross_reads = text * m.attention_layer_count * per_layer
    encoder_bytes = main_weights * (enc_params / m.total_params)
    if artifact is NEMO_IQ4:
        encoder_bytes = NEMO_ENCODER_BYTES
    elif artifact is JAIS_AWQ or artifact is JAIS_FP8:
        encoder_bytes = 2 * enc_params
    encoder = _Phase(
        enc_linear,
        enc_attention,
        encoder_bytes,
        enc_reads,
        frames + p.lookahead_frames,
    )

    cache = per_replica_token_kv_cache_bytes(m, context, prec, pp, tp)
    recurrent, conv = _mamba_state(m, p, prec, tp, pp)
    full_state = sum(_mamba_state(m, p, prec, tp, 1))
    # Charge existing stream history to each new audio query. Fresh offline
    # prefixes use the causal prefill triangle and write the resulting cache.
    prefill_attention = (
        prefix * _decode_attention_work(m, 1, history + prefix / 2, 1)
        if history
        else _prefill_attention_work(m, 1, prefix, 1)
    )
    prefill_reads = prefix * per_replica_token_kv_read_bytes(m, history, prec, 1, tp)
    if prefix:
        prefill_reads += per_replica_token_kv_cache_bytes(m, prefix, prec, 1, tp) + 2 * full_state
    prefill_reads += prefix * m.conditional_memory_lookup_bytes_per_token
    prefill = _Phase(
        2 * p.decoder_params * prefix,
        prefill_attention,
        decoder_bytes(batch * prefix),
        prefill_reads,
        prefix,
    )
    # Average work over the transcript distribution, including quadratic
    # history growth. Each generated position reads self KV and cached cross KV.
    decode_attention = decode_reads = 0.0
    for n in outputs:
        if n:
            mean_context = history + prefix + (n + 1) / 2
            decode_attention += n * _decode_attention_work(m, 1, mean_context, 1) / len(outputs)
            decode_reads += (
                n * per_replica_token_kv_read_bytes(m, mean_context, prec, 1, tp) / len(outputs)
            )
    decode_reads += cross_reads
    decode_reads += text * 2 * full_state + joint_reads
    decode_reads += text * m.conditional_memory_lookup_bytes_per_token
    decode = _Phase(
        2 * (p.decoder_params - cross_params) * text + joint_flops,
        decode_attention + cross_flops,
        (decoder_bytes(batch) - bpp * cross_params) * text + joint_weights,
        decode_reads,
        text + joint_steps,
        text + joint_steps,
    )
    return SpeechChunkWork(
        encoder,
        prefill,
        decode,
        cross_flops,
        cross_projection,
        workspace,
        enc_cache,
        enc_conv + conv,
        predictor,
        cache,
        cross_cache,
        recurrent,
        context,
    )


def _chunk_timing(
    m: Model,
    work: SpeechChunkWork,
    batch: int,
    tp: int,
    pp: int,
    g: GPU,
    prec: str,
    eff: EfficiencyParams,
) -> tuple[float, float]:
    """Seconds for a dependent traversal and for successive filled-pipeline starts."""
    service = boundary = 0.0
    for phase in (work.encoder, work.prefill, work.decode):
        if not phase.positions:
            continue
        compute = (
            operator_compute_seconds(
                g,
                m,
                prec,
                phase.linear_flops,
                phase.attention_flops,
                "decode" if phase is work.decode else "prefill",
            )
            * batch
            / (tp * eff.comp_eff)
        )
        traffic = phase.weight_bytes / tp + batch * phase.state_bytes
        bandwidth = traffic / (g.effective_bw * eff.bw_eff)
        # One collective sequence for a parallel forward, one per dependent
        # generation step. dense_tp is expressed per average pipeline stage.
        comm = communication_breakdown(
            m, tp, pp, batch * phase.positions / phase.passes, phase.positions, g, eff
        )
        service += max(compute, bandwidth) + comm.dense_tp * pp * phase.passes
        boundary += comm.pp_boundary * phase.passes
    positions = max(work.context_positions, work.encoder.positions)
    overhead = (
        1 + eff.overhead * 1.2 + fixed_paged_oh(positions, eff, 0.20)
    ) * _moe_tail_multiplier(m, eff)
    # Assume homogeneous placement across the decoder's stages and serialize
    # transfers conservatively. Only independent microbatches can overlap.
    return (
        (service + boundary) * overhead,
        (service * _pp_peak_fraction(m, pp) + boundary) * overhead,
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
) -> RealtimeCapacityResult | None:
    return _compute_speech_chunk_capacity(
        m, decode_strat, users, g, mu, profiled_non_kv_gb, prec, eff
    )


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
    m = with_speech_recipe(m, prec)
    p = m.realtime_profile
    tp, pp, dp = strat
    if not p or users < 1 or min(tp, pp, dp) < 1:
        return None
    mem = compute_memory(m, tp, pp, g, mu, profiled_non_kv_gb, prec, eff)
    if mem is None:
        return None
    batch = math.ceil(users / dp)
    groups = batch if p.update_seconds else min(pp, batch)
    microbatch = math.ceil(batch / groups)
    work = speech_chunk_work(m, prec, batch=microbatch, tp=tp, pp=pp)
    slots = int(mem.kv_budget / max(work.scratch_bytes, 1))
    if pool := speech_pool_bytes(m, prec):
        if p.audio_chunk_seconds > NEMO_MAX_SECONDS:
            return None
        # The pool already contains KV, recurrent and convolution histories.
        # Leave space for the actual microbatch workspace on top of it.
        slots = min(
            NEMO_SEQUENCES,
            NEMO_POOL // max(work.context_positions, 1),
            math.floor((mem.kv_budget - pool) / max(work.activation_bytes, 1)),
        )
    if batch > slots or work.context_positions > m.max_context_tokens:
        return None
    if p.streaming and eff.sched_budget > 0 and microbatch > eff.sched_budget:
        return None
    latency, interval = _chunk_timing(m, work, microbatch, tp, pp, g, prec, eff)
    # A single-stream wrapper serializes every update. Synchronized live
    # streams must finish the whole wave by the deadline. Offline clips can
    # keep the pipeline filled, bounded by the number of independent groups.
    if p.update_seconds:
        service = groups * latency
    elif p.streaming:
        service = latency + (groups - 1) * interval
    else:
        service = max(latency, groups * interval)
    if not math.isfinite(service) or service <= 0:
        return None
    period = p.update_seconds or p.audio_chunk_seconds
    deadline = min(period, p.target_delay_ms / 1000) if p.streaming else period
    factor = deadline / service
    reference = (
        p.h100_reference_streams
        if (
            g.key == "H100"
            and tp == pp == 1
            and prec == "bf16"
            and p.target_delay_ms == 560
            and period == 0.56
        )
        else 0
    )
    if reference:
        factor = min(factor, reference / batch)
    rate = p.tokens_per_second
    return RealtimeCapacityResult(
        users=users,
        realtime_factor=factor,
        per_user_tps=round(rate * factor, 2),
        total_tps=round(users * rate * factor),
        step_ms=1000 * latency / (period * rate),
        max_slots=slots * dp,
        required_tps=rate,
        chunk_latency_ms=latency * 1000,
        pipeline_interval_ms=interval * 1000,
        reference_streams=reference * dp,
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
    if m.realtime_profile is None:
        return 0
    # Use unrounded headroom. Rounding to 1.000 can admit missed deadlines.
    tp, pp, dp = decode_strat
    if dp < 1:
        return 0
    # The busiest replica serves ceil(users / dp). A fixed cluster ceiling
    # truncates high-throughput recognizers even when every replica has room.
    replica = (tp, pp, 1)
    first = compute_realtime_capacity(m, replica, 1, g, mu, profiled_non_kv_gb, prec, eff)
    if first is None or first.realtime_factor < 1:
        return 0
    best, high = 1, first.max_slots
    while best < high:
        mid = (best + high + 1) // 2
        result = compute_realtime_capacity(m, replica, mid, g, mu, profiled_non_kv_gb, prec, eff)
        if result is not None and result.realtime_factor >= 1:
            best = mid
        else:
            high = mid - 1
    return best * dp
