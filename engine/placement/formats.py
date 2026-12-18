"""Engine placement formats."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

from data import (
    GPU,
    MODELS,
    PRECISIONS,
    Model,
    configured_model,
    default_artifact_id,
)
from engine.inference.execution import resolve_execution
from engine.inference.memory import per_gpu_weight_budget
from engine.inference.parallelism import tp_supported
from engine.inference.speculation import SpecRuntime
from engine.inference.strategies import valid_strategies


def auto_configured_model(model: Model, precision: str, artifact_id: str = "") -> Model:
    """Return the Model view a newly added 'auto' assignment evaluates at ``precision``."""
    artifact_id = artifact_id or default_artifact_id(model, precision)
    if MODELS.get(model.key) is model:
        return configured_model(model.key, artifact_id, "auto", "auto", "auto")
    return replace(
        model,
        selected_artifact_id=artifact_id,
        execution_backend="auto",
        cache_precision="auto",
        recurrent_precision="auto",
    )


def _replica_counts(model: Model, gpu: GPU, mu: float, runtime_gb: float, maximum: int):
    """Only search sizes that could hold one replica.

    More data-parallel replicas cannot help the first request fit. A pool
    may have 100,000 GPUs, but one replica is limited by heads and layers.
    """
    if maximum < 1 or per_gpu_weight_budget(gpu, mu, runtime_gb) <= 0:
        return
    yield 1
    if maximum == 1:
        return
    yield from sorted(
        {
            tp * pp
            for tp in range(1, min(maximum, model.num_heads) + 1)
            if tp_supported(model, tp) and per_gpu_weight_budget(gpu, mu, runtime_gb, tp) > 0
            for pp in range(1, min(maximum // tp, model.pipeline_blocks) + 1)
            if tp * pp > 1
        }
    )


def min_gpu_count_for_pool(
    m: Model,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    max_gpu_count: int,
    spec: SpecRuntime | None = None,
) -> float:
    if resolve_execution(g, m, prec).status == "unsupported":
        return math.inf
    for gpu_count in _replica_counts(m, g, mu, profiled_non_kv_gb, max_gpu_count):
        if valid_strategies(m, gpu_count, g, mu, profiled_non_kv_gb, prec, spec):
            return gpu_count
    return math.inf


def best_precision_need(needs: dict[str, float]) -> tuple[Optional[str], float]:
    finite = [(prec, need) for prec, need in needs.items() if not math.isinf(need)]
    if not finite:
        return None, math.inf
    return min(finite, key=lambda item: (item[1], PRECISIONS.index(item[0])))


def gpu_count_options(max_avail: int, current_count: int, gpu: Optional[GPU]) -> list[int]:
    max_count = max(0, int(max_avail or 0))
    current = min(max(0, int(current_count or 0)), max_count)
    options = {0, current, max_count}

    options.update(range(1, min(max_count, 8) + 1))
    options.update(range(10, min(max_count, 16) + 1, 2))

    for count in (24, 32, 48, 64, 96, 128, 192, 256):
        if count <= max_count:
            options.add(count)

    if gpu is not None:
        node_size = max(int(getattr(gpu, "node_size", 1) or 1), 1)
        for count in range(node_size, max_count + 1, node_size):
            options.add(count)

    return sorted(count for count in options if 0 <= count <= max_count)
