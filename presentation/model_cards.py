"""Presentation model cards."""

from __future__ import annotations

from typing import Optional

from data import (
    EMBEDDING_DOC_BUCKETS,
    GPU,
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
    PRECISIONS,
    artifact_options,
)
from data.groups import _model_kind
from data.quality import quality_evidence
from domain.assignments import GpuPool, ModelAssignment
from domain.configuration import PlannerState
from domain.distributions import avg_dist
from engine.inference.decision import compute_decision
from engine.inference.decode import compute_decode, compute_decode_capacity
from engine.inference.embedding import (
    compute_embedding_distribution,
    embedding_doc_stats,
    embedding_length_options,
    embedding_sequence_length,
)
from engine.inference.memory import host_bytes_by_stage, hybrid_stage_weights, peak_host_bytes
from engine.inference.parallelism import strategy_label
from engine.inference.runtime import required_spec_runtime, spec_optimization_for, spec_runtime_for
from engine.inference.speculation import resolve_spec_runtime
from engine.inference.speech import (
    compute_realtime_capacity,
    compute_realtime_max_users,
    speech_chunk_work,
)
from engine.inference.strategies import valid_strategies
from engine.placement.alternatives import pool_alternatives
from engine.placement.feasibility import prefill_probe, probe_batch_sizes
from engine.placement.formats import (
    gpu_count_options,
)
from engine.placement.resolution import DeploymentEvaluation, assignment_issue, evaluate_deployment
from engine.placement.strategies import preferred_strategy
from presentation.benchmark_reference import runtime_reference
from presentation.cards.drafts import acceptance_source
from presentation.cards.labels import short_artifact_label as short_artifact_label
from presentation.cards.labels import short_gpu_label as short_gpu_label
from presentation.cards.labels import short_note as short_note
from presentation.cards.labels import short_spec_label as short_spec_label
from presentation.cards.options import (
    _comm_alerts,
    _comm_summary,
    _precision_alerts,
    _precision_options,
    _quantization_profile_alerts,
)


def _host_memory_note(am: ModelAssignment, gpu: GPU | None) -> str:
    m = am.model
    host = m.host_weight_bytes(am.prec)
    if not host:
        return ""
    name = "N-gram table" if "N-gram" in m.attention_label else "Engram"
    note = f"System RAM for {name}: {host / 1e9:.3f} GB per model copy"
    if not gpu or not am.gpu_count or min(am.tp, am.pp, am.dp) < 1:
        return note + ". Check available RAM on the target machine."
    stages = host_bytes_by_stage(m, am.prec, am.pp)
    if gpu.unified_memory:
        note += (
            ". Tables share unified memory with GPU weights, runtime and KV. "
            f"Up to {max(stages) / 1e9:.3f} GB per device."
        )
    else:
        peak = peak_host_bytes(stages, am.tp, am.dp, gpu.node_size)
        note += f", outside VRAM. Up to {peak / 1e9:.3f} GB per machine."
        if gpu.system_memory_gb is None:
            return (
                note
                + " Provision host RAM separately. Host capacity and transfer latency are not validated."
            )
        note += f" Installed host RAM is {gpu.system_memory_gb:g} GB per machine."
    return note + " Loader overhead and lookup latency are unmeasured."


def _speculation_details(state, am, model, gpu, spec_runtime, decode_max_slots):
    spec_info = None
    if spec_runtime is not None:
        probe = None
        probe_bs = max(1, min(32, decode_max_slots or 1))
        optimization = None
        if am.spec_k == 0 and gpu and am.gpu_count > 0:
            optimization = spec_optimization_for(state, am, model)
            probe_bs = optimization.probe_concurrency
            if optimization.runtime is not None:
                spec_runtime = optimization.runtime
        if gpu and am.gpu_count > 0 and optimization is None:
            probe = compute_decode(
                model,
                am.tp,
                am.pp,
                probe_bs,
                am.dp,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.in_dist,
                state.out_dist,
                state.decode_efficiency,
                spec_runtime,
            )
        alpha_source, unmeasured_prior = acceptance_source(spec_runtime, state.spec_acceptance)
        spec_info = {
            "profile": spec_runtime.profile,
            "k": spec_runtime.k,
            "alpha": spec_runtime.alpha,
            "alpha_source": alpha_source,
            "unmeasured_prior": unmeasured_prior,
            "tau": spec_runtime.tau,
            "draft_gb": spec_runtime.draft_weight_bytes / 1e9,
            "draft_resident_gb": spec_runtime.additional_weight_bytes / 1e9,
            "bundled": spec_runtime.profile.weights_in_target
            and spec_runtime.additional_weight_bytes == 0,
            "routed": spec_runtime.inactive_expert_bytes > 0,
            "anchor_note": spec_runtime.anchor_note,
            "prefill_note": (
                "The draft reads the target KV cache and allocates no second cache."
                if spec_runtime.profile.shares_target_kv
                else "Prompt work covers target feature and KV projections."
                if spec_runtime.profile.draft_tensors
                else "Prompt work assumes a full draft forward on uncached positions."
            ),
            "proposed_tokens": spec_runtime.proposed_tokens,
            "draft_passes": spec_runtime.passes,
            "anchor_positions": getattr(spec_runtime.profile, "verify_anchor_positions", 0),
            "verify_positions": spec_runtime.k
            + getattr(spec_runtime.profile, "verify_anchor_positions", 0),
            "candidate_feasible": optimization is None or optimization.runtime is not None,
            "accepted_tokens": spec_runtime.tau - 1,
            "probe_bs": probe_bs,
            "speedup": (optimization.speedup if optimization.runtime is not None else 0.0)
            if optimization is not None
            else (probe.spec_speedup if probe else 0.0),
            "beneficial": optimization.beneficial
            if optimization is not None
            else bool(probe and probe.spec_speedup >= 1.0),
            "active": optimization.beneficial if optimization is not None else True,
            "reason": optimization.reason if optimization is not None else "manual k",
        }

    return spec_info


def _modality_details(
    state,
    am,
    model,
    gpu,
    realtime_profile,
    embedding_profile,
    prefill_mem,
    decode_mem,
    embedding_stats,
):
    realtime = None
    if realtime_profile is not None and gpu and am.gpu_count > 0 and decode_mem is not None:
        max_realtime_users = compute_realtime_max_users(
            model,
            (am.tp, am.pp, am.dp),
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.decode_efficiency,
        )
        sample_users = max(max_realtime_users, 1)
        sample = compute_realtime_capacity(
            model,
            (am.tp, am.pp, am.dp),
            sample_users,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.decode_efficiency,
        )
        realtime = {
            "profile": realtime_profile,
            "max_users": max_realtime_users,
            "sample": sample,
            "chunk_work": speech_chunk_work(model, am.prec, tp=am.tp, pp=am.pp),
        }

    decision: dict | None = None
    if model.is_decision_model:
        decision_sample = None
        if gpu and am.gpu_count > 0 and prefill_mem:
            for batch in probe_batch_sizes(am.prefill_dp):
                candidate = compute_decision(
                    model,
                    (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                    batch,
                    state.task_il,
                    gpu,
                    state.mu,
                    state.profiled_non_kv_gb,
                    am.prec,
                    state.prefill_efficiency,
                )
                if candidate and (decision_sample is None or candidate.rps > decision_sample.rps):
                    decision_sample = candidate
        decision = {"profile": model.decision_profile, "sample": decision_sample}
    embedding = None
    if embedding_profile is not None and gpu and am.gpu_count > 0 and prefill_mem is not None:
        if embedding_stats is None:
            embedding_stats = embedding_doc_stats(
                model,
                state.embedding_doc_dist,
                EMBEDDING_DOC_BUCKETS,
                am.prec,
                **embedding_length_options(state),
            )
        best_embedding = None
        for bs in probe_batch_sizes(max(am.prefill_dp, 1)):
            # Distinct from the realtime `sample` bound earlier in this
            # function: two different result types, so two different names.
            embedding_sample = compute_embedding_distribution(
                model,
                (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                bs,
                state.embedding_doc_dist,
                EMBEDDING_DOC_BUCKETS,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefill_efficiency,
                **embedding_length_options(state),
            )
            if embedding_sample is None:
                continue
            if best_embedding is None or embedding_sample.rps > best_embedding.rps:
                best_embedding = embedding_sample
        doc_distribution = []
        weights = []
        total = sum(max(int(v or 0), 0) for v in state.embedding_doc_dist) or 1
        for i, bucket in enumerate(EMBEDDING_DOC_BUCKETS):
            raw = state.embedding_doc_dist[i] if i < len(state.embedding_doc_dist) else 0
            share = max(int(raw or 0), 0) / total
            weights.append(share)
            if share <= 0:
                continue
            clipped = embedding_sequence_length(
                model, bucket.length, **embedding_length_options(state)
            )
            doc_distribution.append(
                {
                    "label": bucket.label,
                    "length": bucket.length,
                    "clipped_length": clipped,
                    "share": share,
                    "color": bucket.color,
                }
            )
        embedding = {
            "profile": embedding_profile,
            "seq_len": round(embedding_stats.mean_seq_len),
            "p50_seq_len": embedding_stats.p50_seq_len,
            "p90_seq_len": embedding_stats.p90_seq_len,
            "p99_seq_len": embedding_stats.p99_seq_len,
            "vectors_per_input": embedding_stats.mean_vectors_per_input,
            "output_kb_per_input": embedding_stats.mean_output_bytes_per_input / 1e3,
            "doc_distribution": doc_distribution,
            "doc_distribution_weights": weights,
            "sample": best_embedding,
        }

    return realtime, decision, embedding


def _build_model_info(
    state: PlannerState,
    am: ModelAssignment,
    gpu_pool: Optional[GpuPool],
    evaluation: DeploymentEvaluation,
) -> dict:
    model = am.model
    gpu = gpu_pool.gpu if gpu_pool else None
    prefill_mem, decode_mem = evaluation.prefill_memory, evaluation.decode_memory
    quant_profiles_by_precision = {
        prec: profile
        for prec in PRECISIONS
        if (profile := model.quantization_profile(prec)) is not None
    }
    quant_profile = model.quantization_profile(am.prec)
    precision_options = _precision_options(model, am.prec)

    strats: list[tuple[int, int, int]] = []
    recommended_label = ""
    recommended_strategy: Optional[tuple[int, int, int]] = None
    spec_runtime = resolve_spec_runtime(
        model, am.spec_method, am.spec_k, state.spec_acceptance, am.prec
    )
    active_spec = spec_runtime_for(state, am, model)
    weight_memory = model.weight_memory(am.prec)
    replica_weight_gb = None
    if model.hybrid_moe:
        if active_spec and active_spec.profile.weights_in_target:
            weight_memory = model.weight_memory(
                am.prec, gpu_bytes=weight_memory.gpu_bytes + active_spec.additional_weight_bytes
            )
        if gpu and am.gpu_count > 0 and am.tp and am.pp:
            stages = hybrid_stage_weights(model, am.tp, am.pp, am.prec, active_spec)
            replica_weight_gb = sum(stages) * am.tp / 1e9
    if gpu and am.gpu_count > 0:
        strats = valid_strategies(
            model,
            am.gpu_count,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            required_spec_runtime(state, am, model, am.prec),
        )
        recommended_strategy = preferred_strategy(state, am, gpu, "decode")
        recommended_label = strategy_label(*recommended_strategy)

    avg_in = avg_dist(state.in_dist, INPUT_BUCKETS)
    avg_out = avg_dist(state.out_dist, OUTPUT_BUCKETS)
    avg_seq = avg_in + avg_out / 2.0
    realtime_profile = getattr(model, "realtime_profile", None)
    embedding_profile = getattr(model, "embedding_profile", None)
    embedding_stats = None
    if realtime_profile is not None:
        avg_seq = float(realtime_profile.state_tokens)
    if embedding_profile is not None:
        embedding_stats = embedding_doc_stats(
            model,
            state.embedding_doc_dist,
            EMBEDDING_DOC_BUCKETS,
            am.prec,
            **embedding_length_options(state),
        )
        avg_seq = float(embedding_stats.mean_seq_len)

    issue = assignment_issue(state, am, evaluation)
    is_text = not (model.is_embedding_model or model.is_decision_model or model.is_asr_model)
    decode_max_slots = 0
    if gpu and is_text and issue is None:
        decode_max_slots = compute_decode_capacity(
            model,
            am.tp,
            am.pp,
            am.dp,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.in_dist,
            state.out_dist,
            state.decode_efficiency,
            active_spec,
        )

    spec_info = _speculation_details(state, am, model, gpu, spec_runtime, decode_max_slots)
    prefill_probe_len = avg_in
    prefill = (
        prefill_probe(state, model, gpu, am.prec, (am.tp, am.pp, am.dp), active_spec)
        if gpu and is_text and prefill_mem
        else None
    )
    prefill_max_batch = prefill.max_batch if prefill else 0

    alternatives = pool_alternatives(state, am, gpu_pool, active_spec)
    topology_label = strategy_label(am.tp, am.pp, am.dp)
    mem = decode_mem
    prefill_kv_gb = f"{prefill_mem.kv_budget / 1e9:.0f}" if prefill_mem else "0"
    decode_kv_gb = f"{decode_mem.kv_budget / 1e9:.0f}" if decode_mem else "0"
    realtime, decision, embedding = _modality_details(
        state,
        am,
        model,
        gpu,
        realtime_profile,
        embedding_profile,
        prefill_mem,
        decode_mem,
        embedding_stats,
    )
    return {
        "am": am,
        "model": model,
        "quality_evidence": quality_evidence(model) if _model_kind(model) == "llm" else None,
        "runtime_reference": runtime_reference(state, am, gpu),
        "gpu_pool": gpu_pool,
        "gpu": gpu,
        "mem": mem,
        "prefill_mem": prefill_mem,
        "decode_mem": None if model.is_decision_model else decode_mem,
        "strats": strats,
        "kv_gb": f"{mem.kv_budget / 1e9:.0f}" if mem else "0",
        "prefill_kv_gb": prefill_kv_gb,
        "decode_kv_gb": decode_kv_gb,
        "max_slots": 0 if model.is_decision_model else decode_max_slots,
        "decode_max_slots": 0 if model.is_decision_model else decode_max_slots,
        "requested_gb": f"{mem.requested / 1e9:.0f}" if mem else "0",
        "profiled_non_kv_total_gb": f"{mem.profiled_non_kv / 1e9:.0f}" if mem else "0",
        "kv_reserved_gb": f"{mem.kv_reserved / 1e9:.0f}" if mem else "0",
        "prefill_max_batch": (
            decision["sample"].max_batch if decision and decision["sample"] else 0
        )
        if model.is_decision_model
        else prefill_max_batch,
        "prefill_probe_len": prefill_probe_len,
        "max_avail": alternatives.max_avail,
        "gpu_count_options": gpu_count_options(alternatives.max_avail, am.gpu_count, gpu),
        "weight_bpp": model.weight_bytes_per_param(am.prec),
        "quant_profiles_by_precision": quant_profiles_by_precision,
        "quant_profile": quant_profile,
        "precision_options": precision_options,
        "artifact_options": artifact_options(model),
        "weight_memory": weight_memory,
        "host_memory_note": _host_memory_note(am, gpu),
        "replica_weight_gb": replica_weight_gb,
        "weight_components": model.weight_components(am.prec),
        "execution": evaluation.execution,
        "kv_format": (
            model.spark_recipe.profile.kv_cache_format
            if model.spark_recipe
            else "fixed mixed runtime layout"
            if model.shared_sparse_attention
            else f"{model.kv_cache_bytes_per_elem(am.prec) * 8:.0f}-bit"
        ),
        "recurrent_format": f"{model.recurrent_bytes_per_elem(am.prec) * 8:.0f}-bit",
        "precision_description": next(
            str(option["description"]) for option in precision_options if option["key"] == am.prec
        ),
        "realtime": realtime,
        "embedding": embedding,
        "decision": decision,
        "spec": spec_info,
        "spec_options": model.available_spec_profiles,
        "mixed_weight_precision": model.uses_mixed_weight_precision(am.prec),
        "fits": mem is not None,
        "decode_fits": decode_mem is not None and not model.is_decision_model,
        "prefill_fits": prefill_mem is not None
        and (decision is None or decision["sample"] is not None),
        "runnable": issue is None,
        "issue": issue,
        "prefill_sample": prefill,
        "recommended_label": recommended_label,
        "recommended_strategy": recommended_strategy,
        "layout_is_recommended": recommended_strategy is None
        or recommended_strategy == (am.tp, am.pp, am.dp),
        "topology_label": topology_label,
        "selected_min_gpu_count": alternatives.selected_min_gpu_count,
        "selected_pool_min_gpu_count": alternatives.selected_pool_min_gpu_count,
        "alt_prec": alternatives.alt_prec,
        "alt_fits_now": alternatives.alt_fits_now,
        "alt_min_gpu_count": alternatives.alt_min_gpu_count,
        "alt_pool_min_gpu_count": alternatives.alt_pool_min_gpu_count,
        "comm_summary": _comm_summary(am.tp, am.pp),
        "precision_alerts": (
            _precision_alerts(am.prec, gpu)
            if am.execution_backend == "legacy"
            else [evaluation.execution.note]
            if evaluation.execution
            else []
        )
        + _quantization_profile_alerts(model, am.prec),
        "alerts": _comm_alerts(model, am.tp, am.pp, am.dp, gpu, avg_seq, state.decode_efficiency),
        "prefill_comm_summary": _comm_summary(am.prefill_tp, am.prefill_pp),
        "decode_comm_summary": _comm_summary(am.tp, am.pp),
        "prefill_alerts": _comm_alerts(
            model,
            am.prefill_tp,
            am.prefill_pp,
            am.prefill_dp,
            gpu,
            prefill_probe_len,
            state.prefill_efficiency,
        ),
        "decode_alerts": _comm_alerts(
            model, am.tp, am.pp, am.dp, gpu, avg_seq, state.decode_efficiency
        ),
        "decode_exceeds_node": bool(gpu and am.tp > gpu.node_size),
        "prefill_exceeds_node": bool(gpu and am.prefill_tp > gpu.node_size),
    }


def get_model_info(state: PlannerState, am: ModelAssignment) -> dict:
    gpu_pool = state.find_gpu(am.gpu_uid)
    gpu = gpu_pool.gpu if gpu_pool else None
    return _build_model_info(state, am, gpu_pool, evaluate_deployment(state, am, gpu))


def get_model_infos(state: PlannerState) -> list[dict]:
    return [get_model_info(state, am) for am in state.models]


def tech_scorecard(state: PlannerState, econ: dict) -> list[dict]:
    """Technical result rows, one per deployed model: can it keep up (status,
    capacity, peak req/s), how fast for users (first-token time for one typical
    prompt; per-user decode speed alone and at full load) and how it fits
    (per-GPU memory split, most concurrent users). Capacity and saturation come
    from the projection; speeds come from the same decode model as the chart.
    """
    by_uid = {row["am_uid"]: row for row in econ["p"]["models"]}
    rows = []
    for info in get_model_infos(state):
        am, model, gpu = info["am"], info["model"], info["gpu"]
        if am.gpu_count <= 0 or gpu is None:
            continue
        projected = by_uid.get(am.uid, {})
        is_text = not (model.is_embedding_model or model.is_asr_model or model.is_decision_model)
        spec = spec_runtime_for(state, am, model)
        speed_alone = speed_full = ttft = None
        slots = int(info["decode_max_slots"] or 0) if is_text else 0
        if is_text and info["runnable"] and info["decode_fits"]:
            alone = compute_decode(
                model,
                am.tp,
                am.pp,
                1,
                am.dp,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.in_dist,
                state.out_dist,
                state.decode_efficiency,
                spec,
            )
            full = (
                compute_decode(
                    model,
                    am.tp,
                    am.pp,
                    slots,
                    am.dp,
                    gpu,
                    state.mu,
                    state.profiled_non_kv_gb,
                    am.prec,
                    state.in_dist,
                    state.out_dist,
                    state.decode_efficiency,
                    spec,
                )
                if slots > 0
                else None
            )
            speed_alone = alone.tps if alone else None
            speed_full = (full.tps / slots) if full and slots else None
            prefill = info["prefill_sample"]
            ttft = prefill.service_time if prefill else None
        mem = info["decode_mem"] or info["prefill_mem"]
        capacity = float(projected.get("daily_tokens_cap", 0.0) or 0.0)
        peak_rps = float(projected.get("peak_rps", 0.0) or 0.0)
        capacity_unit = "tokens"
        native_label = ""
        if not is_text and info["runnable"]:
            # Economics omits modalities with no configured demand. The technical
            # scorecard must still show their estimator capacity, with native units.
            if model.is_asr_model and info["realtime"]:
                streams = info["realtime"]["max_users"]
                capacity = streams * 86400.0
                profile = model.realtime_profile
                peak_rps = streams / (profile.update_seconds or profile.audio_chunk_seconds)
                slots = streams
                capacity_unit = "audio seconds"
                native_label = "ASR"
            else:
                native = info["embedding"] if model.is_embedding_model else info["decision"]
                sample = native["sample"] if native else None
                if sample:
                    capacity = (
                        sample.tps if model.is_embedding_model else sample.input_tps
                    ) * 86400
                    peak_rps = sample.rps
                    slots = sample.max_batch
                capacity_unit = "input tokens"
                native_label = "Embedding" if model.is_embedding_model else "Decision"
        rows.append(
            {
                "info": info,
                "saturated": bool(projected.get("saturated")),
                "utilization": float(projected.get("utilization", 0.0) or 0.0),
                "capacity": capacity,
                "capacity_unit": capacity_unit,
                "native_label": native_label,
                "peak_rps": peak_rps,
                "ttft": ttft,
                "probe_len": int(info["prefill_probe_len"] or 0),
                "speed_alone": speed_alone,
                "speed_full": speed_full,
                "slots": slots,
                "gpu_mem_gb": gpu.mem / 1e9,
                "weights_gb": (mem.budgeted_weights / 1e9) if mem else 0.0,
                "runtime_gb": (mem.profiled_non_kv / 1e9) if mem else 0.0,
                "kv_gb": (mem.kv_reserved / 1e9) if mem else 0.0,
            }
        )
    return rows
