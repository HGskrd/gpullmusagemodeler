"""Domain distributions."""

from __future__ import annotations

import math

from data import (
    Bucket,
)


def normalize_dist(dist: list[int]) -> list[float]:
    total = sum(dist) or 1
    return [v / total for v in dist]


def avg_dist(dist: list[int], buckets: list[Bucket]) -> int:
    weights = normalize_dist(dist)
    return round(sum(bucket.length * weights[i] for i, bucket in enumerate(buckets)))


def dist_percentile(dist: list[int], buckets: list[Bucket], pct: float) -> int:
    pct = min(max(pct, 0.0), 1.0)
    cdf = 0.0
    for share, bucket in zip(normalize_dist(dist), buckets):
        cdf += share
        if pct <= cdf + 1e-9:
            return bucket.length
    return buckets[-1].length if buckets else 0


def aligned_dist(dist: list[int], buckets: list[Bucket]) -> list[int]:
    values = []
    for i in range(len(buckets)):
        raw = dist[i] if i < len(dist) else 0
        values.append(max(int(raw or 0), 0))
    if not any(values) and values:
        values[0] = 1
    return values


def dist_stats(dist: list[int], buckets: list[Bucket]) -> tuple[float, float]:
    weights = normalize_dist(aligned_dist(dist, buckets))
    mean = sum(bucket.length * weights[i] for i, bucket in enumerate(buckets))
    var = sum(((bucket.length - mean) ** 2) * weights[i] for i, bucket in enumerate(buckets))
    return mean, math.sqrt(max(var, 0.0))


def dist_share_leq(dist: list[int], buckets: list[Bucket], limit: int) -> float:
    weights = normalize_dist(dist)
    return sum(weights[i] for i, bucket in enumerate(buckets) if bucket.length <= limit)
