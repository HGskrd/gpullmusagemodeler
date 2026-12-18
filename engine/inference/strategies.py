"""Engine inference strategies."""

from __future__ import annotations

from typing import Optional

from data import (
    GPU,
    Model,
)
from engine.inference.execution import resolve_execution
from engine.inference.memory import (
    per_gpu_weight_budget,
    profiled_non_kv_bytes,
    resident_weights_per_gpu,
)
from engine.inference.parallelism import factor_triples, pp_supported, tp_supported
from engine.inference.speculation import SpecRuntime


def valid_strategies(
    m: Model,
    gpu_count: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    spec: Optional[SpecRuntime] = None,
) -> list[tuple[int, int, int]]:
    if gpu_count <= 0 or resolve_execution(g, m, prec).status == "unsupported":
        return []

    result = []
    fixed_kv = recipe.pool_bytes if (recipe := m.tensorfold) else 0
    for tp, pp, dp in factor_triples(gpu_count):
        if not pp_supported(m, pp) or not tp_supported(m, tp):
            continue
        budget = per_gpu_weight_budget(g, mu, profiled_non_kv_gb, tp)
        if budget <= 0:
            continue
        if resident_weights_per_gpu(m, tp, pp, prec, spec) + fixed_kv <= budget:
            result.append((tp, pp, dp))

    return sorted(
        result,
        key=lambda s: (
            -s[2],
            s[0] > g.node_size,
            -min(s[0], g.node_size),
            s[1],
            s[0],
        ),
    )


def default_strategy(
    m: Model,
    gpu_count: int,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    spec: Optional[SpecRuntime] = None,
) -> tuple[int, int, int]:
    candidates = valid_strategies(m, gpu_count, g, mu, profiled_non_kv_gb, prec, spec)
    if not candidates:
        return (max(gpu_count, 1), 1, 1)

    best = candidates[0]
    best_score = None
    requested = g.mem * mu
    for tp, pp, dp in candidates:
        profiled_non_kv = profiled_non_kv_bytes(tp, profiled_non_kv_gb)
        resident = resident_weights_per_gpu(m, tp, pp, prec, spec)
        kv_headroom = max(0.0, requested - profiled_non_kv - resident)
        score = (
            1 if tp <= g.node_size else 0,
            min(tp, g.node_size),
            dp,
            -pp,
            kv_headroom,
        )
        if best_score is None or score > best_score:
            best = (tp, pp, dp)
            best_score = score
    return best
