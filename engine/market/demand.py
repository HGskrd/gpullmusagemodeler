"""Engine market demand."""

from __future__ import annotations

import math
from typing import cast

from data import (
    DAY_SHAPES,
    DIST_PRESETS,
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
)
from domain.distributions import avg_dist
from engine.inference.constants import LATENT_UNLOCK_STEEPNESS


def project_workload_profile(project, fallback: dict) -> dict:
    """Average in/out lengths for one project's declared workload shape.

    The capacity model still uses the aggregate workload to estimate shared GPU supply, but
    routing economics need the project's own shape. Otherwise a short classification stream
    inherits the blended portfolio's long-output token tax and can look falsely priced out.
    """
    if project.workload_kind != "llm":
        # ASR uses audio seconds; embedding/decision use full formatted input tokens.
        size = (
            1.0
            if project.workload_kind == "asr"
            else max(1.0, float(project.scale_kind["token_multiplier"]))
        )
        return {
            "in_len": size,
            "out_len": 0.0,
            "tokens_per_request": size,
            "task_primitive": project.task_primitive,
            "questions_per_request": project.questions_per_request,
            "options_per_question": 2
            if project.task_primitive == "boolean"
            else project.options_per_question,
        }
    in_preset = DIST_PRESETS.get(getattr(project, "in_pre", "")) or DIST_PRESETS["Chat"]
    out_preset = DIST_PRESETS.get(getattr(project, "out_pre", "")) or DIST_PRESETS["Chat"]
    in_len: float = avg_dist(in_preset["in"], INPUT_BUCKETS)
    out_len: float = avg_dist(out_preset["out"], OUTPUT_BUCKETS)
    if in_len <= 0 or out_len <= 0:
        in_len = float(fallback["in_len"])
        out_len = float(fallback["out_len"])
    return {
        "in_len": in_len,
        "out_len": out_len,
        "tokens_per_request": max(1.0, in_len + out_len),
    }


def workload_profile(state) -> dict:
    """Average in/out lengths from the planner's distributions — a single workload for all models."""
    in_len = avg_dist(state.in_dist, INPUT_BUCKETS)
    out_len = avg_dist(state.out_dist, OUTPUT_BUCKETS)
    return {
        "in_len": in_len,
        "out_len": out_len,
        "tokens_per_request": in_len + out_len,
    }


HOURS = 24


def _day_shape_shares(shape_key: str) -> list[float]:
    """Share of a day's demand arriving in each hour for an interactive day shape."""
    weights = cast(list[float], (DAY_SHAPES.get(shape_key) or DAY_SHAPES["workday"])["weights"])
    total = sum(weights)
    if len(weights) != HOURS or total <= 0:
        return [1.0 / HOURS] * HOURS
    return [w / total for w in weights]


def _peak_over_mean(shares: list[float]) -> float:
    return max(shares) * HOURS if shares else 1.0


def _actual_token_multiplier(token_efficiency: float, in_len: float, out_len: float) -> float:
    """Actual GPU/cloud tokens consumed per useful workload token.

    Token efficiency is an output-token verbosity proxy. Prompts do not get longer just
    because a model thinks or writes more, so only the output side is scaled.
    """
    eff = max(float(token_efficiency), 1e-6)
    useful = max(float(in_len) + float(out_len), 1.0)
    actual = max(float(in_len), 0.0) + max(float(out_len), 0.0) / eff
    return max(actual / useful, 1e-9)


def latent_activation_share(cheapest_pm: float, unlock_price: float) -> float:
    """Smooth latent-demand activation around the configured unlock price.

    A hard threshold makes portfolio demand jump discontinuously when a model becomes
    barely cheap enough. This curve keeps the same midpoint semantics: at the unlock
    price, half the latent pool is active; materially cheaper routes approach 100%.
    """
    if unlock_price <= 0 or math.isinf(cheapest_pm) or cheapest_pm <= 0:
        return 0.0
    ratio = unlock_price / cheapest_pm
    return min(max(1.0 / (1.0 + math.exp(-LATENT_UNLOCK_STEEPNESS * (ratio - 1.0))), 0.0), 1.0)
