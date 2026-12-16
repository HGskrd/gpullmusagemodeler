"""Compare checkpoint requirements against the full pool and currently free devices."""

import math
from dataclasses import dataclass

from data import PRECISIONS
from domain.assignments import GpuPool, ModelAssignment
from domain.configuration import PlannerState
from engine.inference.speculation import SpecRuntime, resolve_spec_runtime
from engine.inference.strategies import valid_strategies
from engine.placement.formats import best_precision_need, min_gpu_count_for_pool


@dataclass(frozen=True)
class PoolAlternatives:
    max_avail: int
    selected_min_gpu_count: int | None
    selected_pool_min_gpu_count: int | None
    alt_prec: str | None
    alt_fits_now: bool
    alt_min_gpu_count: int | None
    alt_pool_min_gpu_count: int | None


def pool_alternatives(
    state: PlannerState,
    am: ModelAssignment,
    gpu_pool: GpuPool | None,
    active_spec: SpecRuntime | None,
) -> PoolAlternatives:
    gpu = gpu_pool.gpu if gpu_pool else None
    model = am.model
    alt_prec = None
    alt_fits_now = False
    selected_min_gpu_count = None
    selected_pool_min_gpu_count = None
    alt_min_gpu_count = None
    alt_pool_min_gpu_count = None
    others_used = sum(
        x.gpu_count for x in state.models if x.uid != am.uid and x.gpu_uid == am.gpu_uid
    )
    max_avail = gpu_pool.count - others_used if gpu_pool else 0
    # gpu is derived from gpu_pool above, so a truthy gpu already implies a
    # pool; name the dependency rather than leaving it to inference.
    if gpu and gpu_pool:
        specs = {
            prec: active_spec
            if prec == am.prec
            else resolve_spec_runtime(model, am.spec_method, am.spec_k, state.spec_acceptance, prec)
            for prec in PRECISIONS
        }
        needs_pool = {
            prec: min_gpu_count_for_pool(
                model, gpu, state.mu, state.profiled_non_kv_gb, prec, gpu_pool.count, specs[prec]
            )
            for prec in PRECISIONS
        }
        needs_now = {
            prec: need if need <= max_avail else math.inf for prec, need in needs_pool.items()
        }
        selected_need = needs_now[am.prec]
        selected_pool_need = needs_pool[am.prec]
        fit_now = [
            prec
            for prec in PRECISIONS
            if prec != am.prec
            and am.gpu_count > 0
            and valid_strategies(
                model,
                am.gpu_count,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                prec,
                specs[prec],
            )
        ]
        if fit_now:
            alt_prec = fit_now[0]
            alt_fits_now = True
            alt_need = needs_now[alt_prec]
            alt_pool_need = needs_pool[alt_prec]
        else:
            alt_prec, alt_pool_need = best_precision_need(
                {prec: need for prec, need in needs_pool.items() if prec != am.prec}
            )
            alt_need = needs_now.get(alt_prec, math.inf) if alt_prec else math.inf
        if not math.isinf(selected_need):
            selected_min_gpu_count = int(selected_need)
        if not math.isinf(selected_pool_need):
            selected_pool_min_gpu_count = int(selected_pool_need)
        if alt_prec and not math.isinf(alt_need):
            alt_min_gpu_count = int(alt_need)
        if alt_prec and not math.isinf(alt_pool_need):
            alt_pool_min_gpu_count = int(alt_pool_need)
    return PoolAlternatives(
        max_avail,
        selected_min_gpu_count,
        selected_pool_min_gpu_count,
        alt_prec,
        alt_fits_now,
        alt_min_gpu_count,
        alt_pool_min_gpu_count,
    )
