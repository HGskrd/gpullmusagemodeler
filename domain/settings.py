"""Domain settings."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import cloud_policy
from data import (
    CORPO_CLOUD_DEFAULT,
    DAY_SHAPES,
    MODEL_CAPABILITIES,
)

PROJECT_FIELD_BOUNDS = {
    "tokens_day": (0.0, 1e12),  # 0 to 1T tokens/day — generous, the UI enforces slider range
    "wtp_per_m": (0.0, 200.0),  # $/M tokens ceiling
    # Task difficulty ∈ [0,1]. Paired with each model's quality via success_rate() to get a
    # per-(project, model) success probability. Higher = harder task, needs smarter model.
    "difficulty": (0.0, 1.0),
    # Job-level success-rate floor. Candidates whose success_rate(model.quality, difficulty)
    # falls below this are rejected.
    "min_success_rate": (0.50, 1.0),
    "quality_floor": (0.0, 1.0),
    # Latent demand that unlocks only when on-prem $/M drops below the project's unlock threshold.
    "latent_jobs_day": (0.0, 1e12),
    "unlock_price_per_m": (0.0, 200.0),
}
ALLOWED_CAPABILITIES = frozenset(MODEL_CAPABILITIES)


class ChartMode(NamedTuple):
    label: str
    workload: str = "llm"
    panel: str = "default"
    uses_assignment_ids: bool = False


CHART_MODES = {
    "userpareto": ChartMode("User Pareto"),
    "usercapacity": ChartMode("User Capacity"),
    "processingpareto": ChartMode("Processing Pareto"),
    "embedquality": ChartMode("Embedding Quality", "embedding", "embed"),
    "asrquality": ChartMode("ASR Quality", "asr", uses_assignment_ids=True),
    "decision": ChartMode("Decision response time", "decision", "decision"),
    "caching": ChartMode("Prompt caching (prototype)", uses_assignment_ids=True),
}
VISIBLE_PLOT_MODES = tuple((key, mode.label) for key, mode in CHART_MODES.items())
DEFAULT_PLOT_MODE = VISIBLE_PLOT_MODES[0][0]
LEGACY_PLOT_MODE_REDIRECTS = {"realtime": "asrquality", "embedding": "embedquality"}
ALLOWED_PLOT_MODES = frozenset(mode for mode, _ in VISIBLE_PLOT_MODES)
DEFAULT_DAY_SHAPE = "workday"
ALLOWED_DAY_SHAPES = frozenset(DAY_SHAPES)
AUTO_MODEL_STRATEGIES = (
    (
        "balanced",
        "Best value / GPU",
        "Picks the compatible models that capture the most WTP-weighted workload value per assigned GPU.",
    ),
    (
        "coverage",
        "Most use cases",
        "Prefers models that satisfy the largest number of active use cases and capability gates.",
    ),
    (
        "quality",
        "Highest quality",
        "Prefers the highest effective model quality and SLO margin among models that fit.",
    ),
    (
        "lean",
        "Fewest GPUs",
        "Picks the smallest viable model set and leaves unused GPUs free instead of filling every pool.",
    ),
    (
        "throughput",
        "Most throughput",
        "Prefers smaller active-parameter and token-efficient models after quality gates are met.",
    ),
)
DEFAULT_AUTO_MODEL_STRATEGY = AUTO_MODEL_STRATEGIES[0][0]
AUTO_MODEL_STRATEGY_LABELS = {key: label for key, label, _ in AUTO_MODEL_STRATEGIES}
ALLOWED_AUTO_MODEL_STRATEGIES = frozenset(AUTO_MODEL_STRATEGY_LABELS)
DEFAULT_SCALE_KIND: dict[str, Any] = {
    "model": "linear",
    "label": "Token demand",
    "unit": "M tokens/day",
    "token_multiplier": 1e6,
    "min": 0.0,
    "max": 5000.0,
    "step": 10.0,
    "formula": "millions of tokens/day",
}


def normalize_plot_mode(mode: Optional[str]) -> str:
    if mode in LEGACY_PLOT_MODE_REDIRECTS:
        return LEGACY_PLOT_MODE_REDIRECTS[mode]
    return mode if mode in ALLOWED_PLOT_MODES else DEFAULT_PLOT_MODE


def normalize_day_shape(shape: Optional[str]) -> str:
    return shape if shape in ALLOWED_DAY_SHAPES else DEFAULT_DAY_SHAPE


def normalize_corpo_cloud(name: Optional[str]) -> str:
    return (
        name if name is not None and name in cloud_policy.corpo_presets() else CORPO_CLOUD_DEFAULT
    )


def normalize_auto_strategy(strategy: Optional[str]) -> str:
    return strategy if strategy in ALLOWED_AUTO_MODEL_STRATEGIES else DEFAULT_AUTO_MODEL_STRATEGY
