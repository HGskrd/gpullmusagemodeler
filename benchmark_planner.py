"""Local planner timings and deterministic output digests. Run in a fresh process."""

import argparse
import copy
import hashlib
import json
from dataclasses import asdict, is_dataclass
from statistics import median
from time import perf_counter

from app import create_app
from data import GPUS, MODELS, artifact_options
from domain.configuration import PlannerState
from domain.hardware import add_gpu
from engine.market.projection import compute_revenue_projection
from engine.placement.selection import auto_select_models
from engine.planning import report
from planner_service import add_model, create_default_scenario, set_model_artifact
from presentation.chart_payload import _build_chart_payload
from presentation.frontier import frontier_rows


def encode(value):
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    raise TypeError(type(value).__name__)


def measure(label, operation, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = operation()
        times.append(round((perf_counter() - start) * 1000, 3))
    digest = hashlib.sha256(json.dumps(result, sort_keys=True, default=encode).encode()).hexdigest()
    print(
        json.dumps(
            dict(
                operation=label, first_ms=times[0], warm_median_ms=median(times[1:]), sha256=digest
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=4)
    count = max(2, parser.parse_args().repeats)
    measure(
        "startup",
        lambda: create_app({"TRACKING_ENABLED": False, "SECRET_KEY": "isolated-timing"}).name,
        count,
    )
    measure("defaults", lambda: [len(s.models) for s in create_default_scenario() if s], count)
    a, b = create_default_scenario()

    def add():
        state = PlannerState()
        add_gpu(state, "H100", 8)
        add_model(state, "l8")
        return state

    def change():
        state = copy.deepcopy(single)
        am = state.models[0]
        set_model_artifact(state, am.uid, am.artifact_id)
        return am.artifact_id, am.tp, am.pp, am.dp

    def select():
        state = copy.deepcopy(a)
        auto_select_models(state)
        return [(m.model_key, m.artifact_id, m.gpu_count) for m in state.models]

    single = add()
    measure(
        "catalog",
        lambda: [list(GPUS), [(k, artifact_options(m)) for k, m in MODELS.items()]],
        count,
    )
    measure("add", lambda: add().models[0].model_key, count)
    measure("artifact", change, count)
    measure("auto", select, count)
    measure("chart", lambda: _build_chart_payload(a, b), count)
    measure("projection", lambda: compute_revenue_projection(a, False), count)
    measure("recommendations", lambda: compute_revenue_projection(a), count)
    measure("study", lambda: report(a, {"search": True, "util": 1}), count)
    measure("frontier", lambda: frontier_rows(a.gpus[0], 10), count)


if __name__ == "__main__":
    main()
