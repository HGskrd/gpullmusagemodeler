"""Engine market outcomes."""

from __future__ import annotations

import math
from dataclasses import replace

from engine.market.results import DemandFates, _ProjectionContext


def price_outcomes(context: _ProjectionContext) -> _ProjectionContext:
    """Aggregate project fates, substitute value, cost, and margin."""
    project_rows = [outcome.to_dict() for outcome in context.project_outcomes]
    total_tokens = sum(row["tokens_day"] for row in project_rows)
    total_served = sum(row["served"] for row in project_rows)
    total_spilled = sum(row["spilled"] for row in project_rows)
    total_leaked = sum(row["leaked"] for row in project_rows)
    total_destroyed = sum(row["destroyed"] for row in project_rows)
    value_served = sum(row["value_served"] for row in project_rows)
    value_spilled = sum(row["value_spilled"] for row in project_rows)
    value_leaked = sum(row["value_leaked"] for row in project_rows)
    value_destroyed = sum(row["value_destroyed"] for row in project_rows)
    value_cloud = value_spilled + value_leaked
    value_lost = value_cloud + value_destroyed
    value_opportunity = value_served + value_lost
    known_cost_day = sum(pool.cost_per_gpu_hour * 24.0 * pool.count for pool in context.state.gpus)
    economics_complete = bool(context.state.gpus) and all(
        pool.cost_per_gpu_hour > 0 for pool in context.state.gpus
    )
    cost_day = known_cost_day if economics_complete or not context.state.gpus else math.nan
    volumes_by_unit: dict[str, dict[str, float]] = {}
    for row in project_rows:
        unit = row.get("workload_unit", "tokens")
        totals = volumes_by_unit.setdefault(unit, {"demand": 0.0, "served": 0.0})
        totals["demand"] += row["tokens_day"]
        totals["served"] += row["served"]
    mixed_units = len(volumes_by_unit) > 1
    metrics = {
        "volumes_by_unit": volumes_by_unit,
        "mixed_workload_units": mixed_units,
        "workload_unit": next(iter(volumes_by_unit), "tokens")
        if not mixed_units
        else "mixed accounting work units",
        "value_served": value_served,
        "value_spilled": value_spilled,
        "value_leaked": value_leaked,
        "value_destroyed": value_destroyed,
        "value_cloud": value_cloud,
        "value_lost": value_lost,
        "cost_day": cost_day,
        "known_cost_day": known_cost_day,
        "economics_complete": economics_complete,
        "cost_per_m_served": math.nan
        if mixed_units or not economics_complete
        else (cost_day * 1e6 / total_served)
        if total_served > 0
        else 0.0,
        "margin_day": value_served - cost_day,
        "revenue_multiple": (value_served / cost_day) if economics_complete else math.nan,
        "token_coverage": math.nan
        if mixed_units
        else (total_served / total_tokens)
        if total_tokens > 0
        else 0.0,
        "value_capture_rate": (value_served / value_opportunity if value_opportunity > 0 else 0.0),
        "baseline_tokens_total": sum(row["baseline_tokens_day"] for row in project_rows),
        "latent_active_tokens_total": sum(row["latent_active_tokens"] for row in project_rows),
    }
    fates = DemandFates(
        total_tokens_day=total_tokens,
        served_tokens_day=total_served,
        spilled_tokens_day=total_spilled,
        leaked_tokens_day=total_leaked,
        destroyed_tokens_day=total_destroyed,
    )
    return replace(context, fates=fates, metrics=metrics)
