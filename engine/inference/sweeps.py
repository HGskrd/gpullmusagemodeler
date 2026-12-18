"""Engine inference sweeps."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    BATCH_SIZES,
    DIST_PRESETS,
    EMBEDDING_DOC_BUCKETS,
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
    Model,
)
from deployment import Deployment
from domain.distributions import avg_dist
from engine.inference.constants import (
    BATCH_AXIS_HEADROOM,
    DATA_BATCH_SIZES,
    REALTIME_USER_SWEEP,
    UNBOUNDED_BATCH,
)
from engine.inference.decode import compute_decode_capacity
from engine.inference.processing import compute_data_capacity
from engine.inference.runtime import spec_runtime_for
from engine.inference.speech import compute_realtime_max_users


def batch_axis_sweep(capacities: list[int], fallback: list[int]) -> list[int]:
    caps = sorted({c for c in capacities if 0 < c < UNBOUNDED_BATCH})
    sweep = set(fallback)
    if not caps:
        return sorted(sweep)

    target = max(max(sweep, default=1), max(2, math.ceil(caps[-1] * (1 + BATCH_AXIS_HEADROOM))))
    value = 1
    while value <= target:
        sweep.add(value)
        value *= 2

    sweep.update(caps)
    sweep.add(target)
    return sorted(sweep)


def embedding_doc_dist_for_state(state) -> list[int]:
    dist = getattr(state, "embedding_doc_dist", None)
    if isinstance(dist, list) and len(dist) == len(EMBEDDING_DOC_BUCKETS):
        return dist

    seq_len = max(int(getattr(state, "task_il", 2048) or 2048), 1)
    nearest = min(
        range(len(EMBEDDING_DOC_BUCKETS)),
        key=lambda i: abs(EMBEDDING_DOC_BUCKETS[i].length - seq_len),
    )
    fallback = [0] * len(EMBEDDING_DOC_BUCKETS)
    fallback[nearest] = 100
    return fallback


def iter_resolved_models(state):
    for am in state.models:
        if am.gpu_count <= 0:
            continue
        gp = state.find_gpu(am.gpu_uid)
        if gp is None:
            continue
        yield am, gp.gpu


def is_decode_pareto_model(model: Model) -> bool:
    return (
        getattr(model, "embedding_profile", None) is None
        and getattr(model, "realtime_profile", None) is None
        and not model.is_decision_model
    )


def get_decode_bs(
    states: Optional[list] = None, *, deployments: Optional[list[Deployment]] = None
) -> list[int]:
    if not states:
        return list(BATCH_SIZES)
    if deployments is None or len(deployments) != len(states):
        raise ValueError("A resolved deployment is required for each planner state.")

    capacities = []
    for state, deployment in zip(states, deployments):
        eff = state.decode_efficiency
        for am in deployment.decode:
            if not is_decode_pareto_model(am.model):
                continue
            gpu = am.gpu_spec
            if gpu is None:
                continue
            capacities.append(
                compute_decode_capacity(
                    am.model,
                    am.tp,
                    am.pp,
                    am.dp,
                    gpu,
                    state.mu,
                    state.profiled_non_kv_gb,
                    am.prec,
                    state.in_dist,
                    state.out_dist,
                    eff,
                    # Auto can fall back to Off through the last target-only KV slot.
                    spec_runtime_for(state, am, am.model) if am.spec_k else None,
                )
            )
    return batch_axis_sweep(capacities, BATCH_SIZES)


def get_realtime_bs(
    states: Optional[list] = None, *, deployments: Optional[list[Deployment]] = None
) -> list[int]:
    if not states:
        return list(REALTIME_USER_SWEEP)
    if deployments is None or len(deployments) != len(states):
        raise ValueError("A resolved deployment is required for each planner state.")

    capacities = []
    for state, deployment in zip(states, deployments):
        for am in deployment.decode:
            if getattr(am.model, "realtime_profile", None) is None:
                continue
            gpu = am.gpu_spec
            if gpu is None:
                continue
            capacities.append(
                compute_realtime_max_users(
                    am.model,
                    (am.tp, am.pp, am.dp),
                    gpu,
                    state.mu,
                    state.profiled_non_kv_gb,
                    am.prec,
                    state.decode_efficiency,
                )
            )
    return batch_axis_sweep(capacities, REALTIME_USER_SWEEP)


def get_processing_pareto_bs(states: Optional[list] = None) -> list[int]:
    if not states:
        return list(DATA_BATCH_SIZES)

    capacities = []
    for state in states:
        for preset in DIST_PRESETS.values():
            in_len = avg_dist(preset["in"], INPUT_BUCKETS)
            out_len = avg_dist(preset["out"], OUTPUT_BUCKETS)
            for am, gpu in iter_resolved_models(state):
                if not is_decode_pareto_model(am.model):
                    continue
                capacities.append(
                    compute_data_capacity(
                        am.model,
                        (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                        (am.tp, am.pp, am.dp),
                        in_len,
                        out_len,
                        gpu,
                        state.mu,
                        state.profiled_non_kv_gb,
                        am.prec,
                        state.prefix_hit_rate,
                        state.prefill_efficiency,
                        state.decode_efficiency,
                        spec_runtime_for(state, am, am.model),
                    )
                )
    return batch_axis_sweep(capacities, DATA_BATCH_SIZES)
