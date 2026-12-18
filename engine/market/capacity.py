"""Engine market capacity."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    GPU,
)
from data.use_case_modalities import model_workload_kind
from engine.inference.constants import DATA_BATCH_SIZES
from engine.inference.decision import compute_decision
from engine.inference.embedding import compute_embedding
from engine.inference.geometry import attention_residual_scratch_bytes
from engine.inference.memory import compute_memory, sequence_capacity
from engine.inference.overheads import effective_prefill_length
from engine.inference.processing import compute_data, compute_data_capacity
from engine.inference.results import DeploymentPeakResult
from engine.inference.runtime import spec_runtime_for
from engine.inference.speech import compute_realtime_max_users
from engine.inference.sweeps import batch_axis_sweep
from engine.market.demand import generated_tokens, local_context_supported


def native_deployment_capacity(state, am, gpu: GPU, profile: dict) -> tuple[float, float]:
    """Daily work units and tasks/s, using native capacity without a decode proxy.

    ASR is conservatively capped at realtime audio seconds (also for batch jobs).
    Embedding/decision requests contain only input tokens, with no prefix savings.
    Context overflow is rejected, never silently truncated.
    """
    model = am.model
    strat = (am.tp, am.pp, am.dp)
    if model.is_asr_model:
        users = compute_realtime_max_users(
            model,
            strat,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.decode_efficiency,
        )
        if profile.get("streaming_required") and not model.realtime_profile.streaming:
            return 0.0, 0.0
        return users * 86400.0, float(users)
    if model.decision_profile:
        primitive = str(profile.get("task_primitive", "choice"))
        questions = int(profile.get("questions_per_request", 1))
        options = int(profile.get("options_per_question", 4))
        if not model.decision_profile.supports_request(primitive, questions, options):
            return 0.0, 0.0
    seq = max(1, math.ceil(profile["in_len"]))
    native_profile = model.decision_profile if model.is_decision_model else model.embedding_profile
    if native_profile is None:
        return 0.0, 0.0
    query = bool(profile.get("embedding_query"))
    limit = (
        model.embedding_profile.input_limit(query=query)
        if model.embedding_profile
        else native_profile.max_sequence_length
    )
    if seq > limit:
        return 0.0, 0.0
    best_rps = 0.0
    for bs in DATA_BATCH_SIZES:
        if model.decision_profile:
            decision = compute_decision(
                model,
                strat,
                bs,
                seq,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefill_efficiency,
                task_primitive=primitive,
                questions_per_request=questions,
                options_per_question=options,
            )
            rps = decision.rps if decision else 0.0
        else:
            embedding = compute_embedding(
                model,
                strat,
                bs,
                seq,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefill_efficiency,
                query=query,
            )
            rps = embedding.rps if embedding else 0.0
        best_rps = max(best_rps, rps)
    return best_rps * 86400.0 * seq, best_rps


def deployment_fits_request(state, me, prefix):
    """Reuse the two phase budgets to check every shape before averaging."""
    am, m, gpu = me["am"], me["model"], me["gpu"]
    tp, pp, prec = am.tp, am.pp, am.prec
    spec = spec_runtime_for(state, am, m)
    draft_limit = spec.profile.draft_max_context if spec else 0
    args = (m, tp, pp, gpu, state.mu, state.profiled_non_kv_gb, prec)
    pre, dec = state.prefill_efficiency, state.decode_efficiency
    pf_mem = compute_memory(*args, pre, spec, dp=am.dp)
    dec_mem = compute_memory(*args, dec, spec, dp=am.dp)
    prompts: dict[int, bool] = {}

    def fits(shape):
        if not pf_mem or not dec_mem or not local_context_supported(m, shape, draft_limit):
            return False
        prompt = shape["in_len"]
        if prompt not in prompts:
            fresh = effective_prefill_length(prompt, prefix)
            scratch = attention_residual_scratch_bytes(m, fresh, prec, pp, tp)
            prompts[prompt] = (
                sequence_capacity(m, prompt, prec, pp, tp, spec, pf_mem, pre, scratch) > 0
            )
        mean = prompt + generated_tokens(m, shape) / 2
        return prompts[prompt] and sequence_capacity(m, mean, prec, pp, tp, spec, dec_mem, dec) > 0

    return fits


def _deployment_capacity_for_profile(
    state,
    am,
    gpu: GPU,
    profile: dict,
    peak_factor: float,
    prefix_hit_rate: Optional[float] = None,
) -> tuple[float, float]:
    """Return shape-specific daily token capacity and peak RPS.

    Capacity is recomputed for each workload shape. Routing consumes a shared
    normalized deployment-time fraction, so long and short requests no longer
    spend an interchangeable blended token budget.
    """
    in_len = int(profile["in_len"])
    out_len = generated_tokens(am.model, profile)
    prefix_rate = (
        state.prefix_hit_rate
        if prefix_hit_rate is None
        else min(max(float(prefix_hit_rate), 0.0), 1.0)
    )
    if model_workload_kind(am.model) != "llm":
        daily, rps = native_deployment_capacity(state, am, gpu, profile)
        return daily / max(float(peak_factor), 1.0), rps
    cap = compute_data_capacity(
        am.model,
        (am.prefill_tp, am.prefill_pp, am.prefill_dp),
        (am.tp, am.pp, am.dp),
        in_len,
        out_len,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        prefix_rate,
        state.prefill_efficiency,
        state.decode_efficiency,
        spec_runtime_for(state, am, am.model),
    )
    batch_sizes = batch_axis_sweep([cap], DATA_BATCH_SIZES)
    best = _best_deployment_result_for_model(
        state,
        am,
        gpu,
        in_len,
        out_len,
        batch_sizes,
        prefix_rate,
    )
    peak_rps = best.rps if best and best.rps > 0 else 0.0
    # Booking divides actual token capacity by the verbosity multiplier
    # once. Only the inference probe needs integral output positions.
    tokens_per_request = max(
        float(profile["in_len"]) + profile["out_len"] / max(am.model.token_efficiency, 1e-6), 1.0
    )
    daily_tokens = (
        peak_rps * 86400.0 * tokens_per_request / max(float(peak_factor), 1.0)
        if peak_rps > 0
        else 0.0
    )
    return daily_tokens, peak_rps


def _best_deployment_result_for_model(
    state,
    am,
    gpu: GPU,
    in_len: int,
    out_len: int,
    batch_sizes: list[int],
    prefix_hit_rate: Optional[float] = None,
) -> Optional[DeploymentPeakResult]:
    prefix_rate = (
        state.prefix_hit_rate
        if prefix_hit_rate is None
        else min(max(float(prefix_hit_rate), 0.0), 1.0)
    )
    best: Optional[DeploymentPeakResult] = None
    spec = spec_runtime_for(state, am, am.model)
    for bs in batch_sizes:
        result = compute_data(
            am.model,
            (am.prefill_tp, am.prefill_pp, am.prefill_dp),
            (am.tp, am.pp, am.dp),
            bs,
            in_len,
            out_len,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            prefix_rate,
            state.prefill_efficiency,
            state.decode_efficiency,
            spec,
        )
        if result is None:
            continue

        candidate = DeploymentPeakResult(
            tps=result.tps,
            rps=result.rps,
            batch_size=bs,
            prefill_frac=result.prefill_frac,
        )
        if best is None:
            best = candidate
            continue

        if candidate.tps > best.tps:
            best = candidate
            continue
        if candidate.tps == best.tps and candidate.batch_size < best.batch_size:
            best = candidate
    return best
