"""Deployment-specific benchmark matching and reproducible load experiments."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from statistics import median


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:20]


def number(value, name, low=0, high=1e12):
    try:
        x = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"Enter a number for {name}.") from None
    if not math.isfinite(x) or not low <= x <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}.")
    return x


def calibration(records, probes):
    """Fit only repeated observations of the exact operating point. Reserve holdouts."""
    if not isinstance(records, list) or len(records) > 2000:
        raise ValueError("Supply up to 2,000 measurements.")
    groups = defaultdict(list)
    for r in records:
        if not isinstance(r, dict) or not isinstance(r.get("id"), str):
            raise ValueError("Each measurement needs a probe id.")
        if r["id"] not in probes:
            continue
        if not all(
            isinstance(r.get(k), str) and r[k].strip()
            for k in ("driver", "runtime", "checkpoint", "run")
        ):
            raise ValueError("Include driver, runtime, checkpoint and unique run.")
        key = r["id"]
        rate = number(r.get("rps"), "Measured requests/s", 1e-9)
        groups[key].append((r, rate))
    fits = {}
    for key, rows in groups.items():
        if (
            len({r["run"] for r, _ in rows}) != len(rows)
            or len({(r["driver"], r["runtime"], r["checkpoint"]) for r, _ in rows}) != 1
        ):
            raise ValueError("Use unique runs and one software/checkpoint revision per probe.")
        train = [rate for r, rate in rows if not r.get("holdout")]
        test = [rate for r, rate in rows if r.get("holdout")]
        if not train:
            continue
        center = median(train)
        fits[key] = dict(
            n=len(train),
            low=min(train),
            high=max(train),
            median=center,
            factor=center / probes[key]["rps"],
            holdouts=len(test),
            raw_error=median(abs(probes[key]["rps"] / v - 1) for v in test) if test else None,
            fitted_error=median(abs(center / v - 1) for v in test) if test else None,
        )
    return fits


def queue_trace(rps, arrival, burst, seconds, deadline, seed=42):
    """One-second fluid FIFO with alternating 10-second bursts and a finite waiting room."""
    rng = random.Random(seed)
    queue = lost = total = 0.0
    waits = []
    for t in range(seconds):
        intensity = burst if t % 60 < 10 else (60 - 10 * burst) / 50
        demand = arrival * intensity * rng.uniform(0.8, 1.2)
        total += demand
        queue += demand
        served = min(queue, rps)
        queue -= served
        excess = max(0.0, queue - rps * deadline)
        lost += excess
        queue -= excess
        waits.append(queue / rps if rps else 0)
    return dict(
        p95_s=sorted(waits)[math.ceil(0.95 * seconds) - 1],
        dropped=lost,
        arrivals=total,
        pending=queue,
        completed=total - lost - queue,
    )


def mixed_trace(loads, rates, burst, deadline, seed=42):
    """Stress the busiest deployment with a reproducible mix of its admitted work.

    Queues contain service seconds. A full second of work can be consumed per
    step. Interactive traffic has priority and a backlog limit. Batch work
    waits for spare time. Shape-specific capacity already accounts for batching.
    """
    rng = random.Random(seed)
    pressure: defaultdict[int, float] = defaultdict(float)
    for (device, pid, _batch), volume in loads.items():
        pressure[device] += volume / rates[pid] / 86400
    if not pressure:
        return None
    device = max(pressure, key=pressure.__getitem__)
    arrivals = [(v / rates[pid] / 86400, b) for (d, pid, b), v in loads.items() if d == device]
    queue = [0.0, 0.0]
    waits = []
    lost = offered = served = 0.0
    for t in range(600):
        scale = burst if t % 60 < 10 else (60 - 10 * burst) / 50
        for load, batch in arrivals:
            work = load * (1 if batch else scale) * rng.uniform(0.8, 1.2)
            offered += work
            queue[int(batch)] += work
        available = 1.0
        for i in range(2):
            used = min(queue[i], available)
            queue[i] -= used
            available -= used
            served += used
        lost += max(0.0, queue[0] - deadline)
        queue[0] = min(queue[0], deadline)
        waits.append(queue[0])
    return dict(
        device=device,
        shapes=len(arrivals),
        offered=offered,
        served=served,
        pending=sum(queue),
        dropped=lost,
        p95_s=sorted(waits)[569],
    )


def collect(probes, runs):
    """Normalize external steady-state run counters, retaining measured metadata."""
    index = {p["id"]: p for p in probes}
    rows = []
    for run in runs:
        if (
            not isinstance(run, dict)
            or not isinstance(run.get("id"), str)
            or run["id"] not in index
        ):
            raise ValueError("Run does not match an exported probe.")
        seconds = number(run.get("duration_s"), "duration_s", 0.001)
        completed = number(run.get("completed"), "completed", 1)
        if not completed.is_integer() or not isinstance(run.get("holdout", False), bool):
            raise ValueError("Use an integer completion count and boolean holdout.")
        row = dict(run, rps=completed / seconds)
        for k in (
            "resident_gb",
            "kv_gb",
            "ttft_ms",
            "itl_ms",
            "prefill_tps",
            "decode_tps",
            "concurrency",
            "power_w",
        ):
            if k in run:
                row[k] = number(run[k], k)
        rows.append(row)
    return dict(records=rows, fits=calibration(rows, index))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Score independently measured runs against planner probes."
    )
    parser.add_argument("probes", type=Path)
    parser.add_argument("runs", type=Path, help="One JSON record per line")
    args = parser.parse_args()
    with args.runs.open(encoding="utf-8") as stream:
        measured = collect(
            json.loads(args.probes.read_text(encoding="utf-8")),
            (json.loads(line) for line in stream if line.strip()),
        )
    print(json.dumps(measured, indent=2, allow_nan=False))
