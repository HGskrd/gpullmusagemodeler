"""Engine market environment."""

from __future__ import annotations

import math
from dataclasses import replace

from data import (
    DEFAULT_COUNTRY,
)
from engine.market.demand import HOURS
from engine.market.results import ModelUtilization, _ProjectionContext


def calculate_environmental_impact(context: _ProjectionContext) -> _ProjectionContext:
    """Calculate routed-energy impact and per-deployment utilization rows."""
    supply = context.supply
    co2_numer_gco2 = sum(row["served_co2_g_day"] for row in supply)
    served_attempt_tasks = sum(row["served_tasks"] for row in supply)
    model_rows = []
    total_cap_tokens_day = sum(row["daily_tokens_cap"] for row in supply)
    total_actual_served_tokens_day = sum(row["served_tokens"] for row in supply)
    total_gpu_weight = sum(max(row["gpu_count"], 0) for row in supply)
    time_utilization = (
        sum(row.get("used_fraction", 0.0) * max(row["gpu_count"], 0) for row in supply)
        / total_gpu_weight
        if total_gpu_weight > 0
        else 0.0
    )
    for row in supply:
        cap = row["daily_tokens_cap"]
        util = row.get("used_fraction", 0.0)
        # Saturated: at least one hour fully booked (demand was turned away then).
        saturated = cap > 0 and min(row.get("remaining_h", [1.0])) <= 0.01 / HOURS
        served_tasks = row["served_tasks"]
        tokens_per_task = row["served_tokens"] / served_tasks if served_tasks > 0 else 0.0
        co2_day_gco2 = row["served_co2_g_day"] / served_tasks if served_tasks > 0 else 0.0
        co2_night_gco2 = row["served_co2_g_night"] / served_tasks if served_tasks > 0 else 0.0
        model_rows.append(
            {
                "am_uid": row["am_uid"],
                "model": row["model"],
                "name": row["model"].name,
                "color": row["model"].color,
                "quality": row["quality"],
                "effective_quality": row["effective_quality"],
                "quality_confidence": row["quality_confidence"],
                "token_efficiency": row["token_efficiency"],
                "gpu_count": row["gpu_count"],
                "peak_rps": row["peak_rps"],
                "daily_tokens_cap": cap,
                "served_tokens": row["served_tokens"],
                "utilization": util,
                "internal_pm": math.nan
                if not row["cost_known"]
                else (0.0 if math.isinf(row["internal_pm"]) else row["internal_pm"]),
                "internal_input_pm": (
                    math.nan
                    if not row["cost_known"]
                    else (0.0 if math.isinf(row["internal_pm"]) else row["internal_pm"])
                ),
                "internal_output_pm": (
                    math.nan
                    if not row["cost_known"]
                    else 0.0
                    if math.isinf(row["internal_pm"])
                    else row["internal_pm"] / max(row["token_efficiency"], 1e-6)
                ),
                "gpu_cost_day": row["gpu_cost_day"] if row["cost_known"] else math.nan,
                "cost_known": row["cost_known"],
                "tokens_per_task": tokens_per_task,
                "country": row.get("country", DEFAULT_COUNTRY),
                "grid_gco2_per_kwh_day": row.get("grid_gco2_per_kwh_day", 0.0),
                "grid_gco2_per_kwh_night": row.get("grid_gco2_per_kwh_night", 0.0),
                "co2_g_per_task_day": co2_day_gco2,
                "co2_g_per_task_night": co2_night_gco2,
                "co2_kg_day": row["served_co2_g_day"] / 1000.0,
                "saturated": saturated,
                "runnable": row["runnable"],
                "status": (
                    "NOT RUNNABLE"
                    if not row["runnable"]
                    else "SATURATED"
                    if saturated
                    else "IDLE"
                    if util < 0.05
                    else "OK"
                ),
            }
        )
    metrics = context.metrics | {
        "co2_kg_day_total": co2_numer_gco2 / 1000.0,
        "co2_g_per_task_avg": (
            co2_numer_gco2 / served_attempt_tasks if served_attempt_tasks > 0 else 0.0
        ),
        "total_cap_tokens_day": total_cap_tokens_day,
        "actual_served_tokens": total_actual_served_tokens_day,
        "utilization": time_utilization,
    }
    return replace(
        context,
        model_utilizations=tuple(ModelUtilization.from_dict(row) for row in model_rows),
        metrics=metrics,
    )
