"""Domain project."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from data import (
    DIST_PRESETS,
    SCALE_MODELS,
    normalize_quality_domain,
    normalize_quality_weights,
)
from data.task_primitives import normalize_task_count, normalize_task_primitive
from data.use_case_modalities import normalize_workload_kind
from domain.settings import (
    ALLOWED_CAPABILITIES,
    DEFAULT_DAY_SHAPE,
    DEFAULT_SCALE_KIND,
    PROJECT_FIELD_BOUNDS,
    normalize_day_shape,
)


@dataclass
class Project:
    """Demand-side input: a workload stream (tokens/day) with a task-difficulty axis and a
    ceiling price ($/M tokens). Drives the internal-market routing. Candidate models are
    scored by success_rate(model.quality, project.difficulty) and filtered by min_success_rate."""

    uid: int
    name: str
    difficulty: float  # ∈ [0,1]; paired with model.quality via success_rate()
    tokens_day: float  # total daily token demand
    wtp_per_m: float  # willingness-to-pay, $/M tokens
    scale_value: Optional[float] = None  # organization-specific scale in the use-case's native unit
    scale_kind: dict[str, Any] = field(default_factory=dict)
    # Built-in use-case definition this instance follows. "custom" means the card owns
    # its definition directly. Scale remains on the instance either way.
    kind_key: str = "custom"
    # Routing family; native stages use their own capacity model and units.
    workload_kind: str = "llm"
    task_primitive: str = "choice"
    questions_per_request: int = 1
    options_per_question: int = 4
    # Fixed volume: ignores the config's company size and tech-savviness multiplier.
    scale_locked: bool = False
    # Batch work runs whenever GPUs are free (it fills the troughs left by interactive
    # traffic); interactive work arrives on `day_shape`.
    batch_eligible: bool = False
    day_shape: str = DEFAULT_DAY_SHAPE
    # Hard capability gates: a model must supply ALL listed capabilities to be eligible.
    requires: frozenset[str] = frozenset()
    # Quality SLO: project rejects any candidate whose success_rate(model.quality, difficulty)
    # falls below this floor.
    min_success_rate: float = 0.85
    # Absolute effective-quality floor. This prevents tiny/uncertain models from clearing very
    # easy tasks only because the sigmoid threshold is low.
    quality_floor: float = 0.0
    # Latent demand — hidden workload that activates smoothly as on-prem $/M falls toward
    # unlock_price_per_m. Only modeled when the state's price_driven_demand is on.
    latent_jobs_day: float = 0.0
    unlock_price_per_m: float = 0.0
    # Catalog-owned empirical prior: share of prompt tokens expected to hit
    # Automatic Prefix Caching for this workload archetype.
    prefix_hit_rate: float = 0.0
    # Per-project input / output length preset. The aggregate state.in_dist / state.out_dist
    # used by calc.py are a demand-weighted blend across all projects' presets.
    in_pre: str = "Chat"
    out_pre: str = "Chat"
    # Benchmark family used to evaluate model fit for this workload. Sparse model-domain
    # anchors fall back to the model's global quality.
    quality_domain: str = "general"
    # Normalized multi-axis model-fit contract. Empty/legacy payloads become a one-hot
    # vector at quality_domain.
    quality_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not self.kind_key:
            self.kind_key = "custom"
        if not isinstance(self.requires, frozenset):
            self.requires = frozenset(c for c in (self.requires or ()) if c in ALLOWED_CAPABILITIES)
        self.workload_kind = normalize_workload_kind(self.workload_kind)
        self.task_primitive = normalize_task_primitive(self.task_primitive)
        self.questions_per_request = normalize_task_count(self.questions_per_request)
        self.options_per_question = max(2, normalize_task_count(self.options_per_question, 4))
        self.difficulty = min(max(float(self.difficulty), 0.0), 1.0)
        self.scale_kind = _normalize_scale_kind({"scale_kind": getattr(self, "scale_kind", {})})
        if self.scale_value is None:
            self.scale_value = tokens_to_scale_value(float(self.tokens_day), self.scale_kind)
        else:
            self.scale_value = max(0.0, float(self.scale_value))
            self.tokens_day = scale_value_to_tokens(self.scale_value, self.scale_kind)
        self.tokens_day = _bounded_project_value("tokens_day", self.tokens_day)
        self.scale_value = tokens_to_scale_value(self.tokens_day, self.scale_kind)
        self.quality_floor = min(max(float(getattr(self, "quality_floor", 0.0)), 0.0), 1.0)
        self.day_shape = normalize_day_shape(getattr(self, "day_shape", DEFAULT_DAY_SHAPE))
        self.prefix_hit_rate = min(max(float(getattr(self, "prefix_hit_rate", 0.0)), 0.0), 1.0)
        self.quality_domain = normalize_quality_domain(getattr(self, "quality_domain", "general"))
        self.quality_weights = normalize_quality_weights(
            getattr(self, "quality_weights", None),
            self.quality_domain,
        )
        self.quality_domain = max(
            self.quality_weights,
            key=lambda domain: (self.quality_weights[domain], domain == self.quality_domain),
        )
        if self.in_pre not in DIST_PRESETS:
            self.in_pre = "Chat"
        if self.out_pre not in DIST_PRESETS:
            self.out_pre = "Chat"


def _payload_optional_float(source: dict, key: str) -> Optional[float]:
    try:
        value = source.get(key)
    except AttributeError:
        return None
    if value in (None, ""):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _positive_payload_float(source: dict, key: str, default: float) -> float:
    value = _payload_optional_float(source, key)
    if value is None or value <= 0.0:
        return float(default)
    return float(value)


def _normalize_scale_kind(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    nested = raw["scale_kind"] if isinstance(raw.get("scale_kind"), dict) else {}
    source = {**nested}
    for flat_key, nested_key in (
        ("scale_model", "model"),
        ("scale_label", "label"),
        ("scale_unit", "unit"),
        ("scale_formula", "formula"),
        ("scale_token_multiplier", "token_multiplier"),
        ("tokens_per_scale_unit", "token_multiplier"),
        ("scale_min", "min"),
        ("scale_max", "max"),
        ("scale_step", "step"),
    ):
        if flat_key in raw and nested_key not in source:
            source[nested_key] = raw[flat_key]

    model = str(source.get("model") or DEFAULT_SCALE_KIND["model"]).strip()
    if model not in SCALE_MODELS:
        model = "custom"
    unit = (
        str(source.get("unit") or DEFAULT_SCALE_KIND["unit"]).strip()[:48]
        or DEFAULT_SCALE_KIND["unit"]
    )
    label = str(source.get("label") or "Scale").strip()[:48] or "Scale"
    formula = str(
        source.get("formula") or raw.get("scale_hint") or DEFAULT_SCALE_KIND["formula"]
    ).strip()[:180]
    token_multiplier = _positive_payload_float(
        source, "token_multiplier", DEFAULT_SCALE_KIND["token_multiplier"]
    )
    min_value = _payload_optional_float(source, "min")
    max_value = _payload_optional_float(source, "max")
    step = _positive_payload_float(source, "step", DEFAULT_SCALE_KIND["step"])
    if min_value is None:
        min_value = float(DEFAULT_SCALE_KIND["min"])
    if max_value is None or max_value <= min_value:
        max_value = max(float(DEFAULT_SCALE_KIND["max"]), min_value + step)
    return {
        "model": model,
        "label": label,
        "unit": unit,
        "token_multiplier": token_multiplier,
        "min": float(min_value),
        "max": float(max_value),
        "step": float(step),
        "formula": formula,
    }


def scale_value_to_tokens(scale_value: float, scale_kind: dict[str, Any] | None) -> float:
    kind = _normalize_scale_kind({"scale_kind": scale_kind or {}})
    value = max(0.0, float(scale_value or 0.0))
    factor = max(float(kind["token_multiplier"]), 0.0)
    if kind["model"] == "quadratic":
        return value * value * factor
    return value * factor


def tokens_to_scale_value(tokens_day: float, scale_kind: dict[str, Any] | None) -> float:
    kind = _normalize_scale_kind({"scale_kind": scale_kind or {}})
    tokens = max(0.0, float(tokens_day or 0.0))
    factor = max(float(kind["token_multiplier"]), 1e-9)
    if kind["model"] == "quadratic":
        return math.sqrt(tokens / factor)
    return tokens / factor


def scale_decimals(scale_kind: dict[str, Any] | None) -> int:
    step = _normalize_scale_kind({"scale_kind": scale_kind or {}})["step"]
    if step >= 1:
        return 0
    text = f"{step:.6f}".rstrip("0")
    return max(0, len(text.partition(".")[2]))


def format_scale_value(value: float, scale_kind: dict[str, Any] | None = None) -> str:
    decimals = scale_decimals(scale_kind)
    return f"{float(value):.{decimals}f}"


def _payload_float(source: dict, key: str, default: float) -> float:
    try:
        value = float(source.get(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _bounded_project_value(field_name: str, value: float) -> float:
    lo, hi = PROJECT_FIELD_BOUNDS[field_name]
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite.")
    return min(max(numeric, lo), hi)
