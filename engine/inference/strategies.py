"""Engine inference strategies."""

from __future__ import annotations

from typing import Optional

from data import (
    GPU,
    Model,
)
from data.asr_artifacts import with_speech_recipe
from engine.inference.execution import resolve_execution
from engine.inference.memory import layout_memory, spark_fits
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

    if recipe := m.spark_recipe:
        if spec or gpu_count % recipe.tp or not spark_fits(recipe, g, mu, profiled_non_kv_gb):
            return []
        return [(recipe.tp, 1, gpu_count // recipe.tp)]

    result = []
    m = with_speech_recipe(m, prec)
    for tp, pp, dp in factor_triples(gpu_count):
        if not pp_supported(m, pp) or not tp_supported(m, tp):
            continue
        if layout_memory(m, tp, pp, dp, g, mu, profiled_non_kv_gb, prec, spec) is not None:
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

    if len(candidates) == 1:
        return candidates[0]
    best = candidates[0]
    best_score = None
    for tp, pp, dp in candidates:
        allocation = layout_memory(m, tp, pp, dp, g, mu, profiled_non_kv_gb, prec, spec)
        assert allocation is not None
        score = (
            1 if tp <= g.node_size else 0,
            min(tp, g.node_size),
            dp,
            -pp,
            allocation.kv_reserved,
        )
        if best_score is None or score > best_score:
            best = (tp, pp, dp)
            best_score = score
    return best
