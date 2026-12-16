"""Domain projects."""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Optional

from data import (
    DIST_PRESETS,
    MODEL_CAPABILITIES,
    PROJECT_PRESETS,
    QUALITY_DOMAINS,
    SCALE_MODELS,
    USE_CASE_PREFIX_HIT_RATES,
    normalize_quality_domain,
    normalize_quality_weights,
)
from data.task_primitives import normalize_task_count, normalize_task_primitive
from data.use_case_modalities import normalize_workload_kind
from domain.configuration import PlannerState, _sync_aggregate_distribution
from domain.demand import demand_multiplier
from domain.identity import _next_uid
from domain.project import (
    Project,
    _bounded_project_value,
    _normalize_scale_kind,
    _payload_float,
    _payload_optional_float,
    format_scale_value,
    scale_decimals,
    scale_value_to_tokens,
    tokens_to_scale_value,
)
from domain.revisions import bumps_revision
from domain.settings import (
    ALLOWED_CAPABILITIES,
    ALLOWED_DAY_SHAPES,
    DEFAULT_DAY_SHAPE,
    DEFAULT_SCALE_KIND,
    PROJECT_FIELD_BOUNDS,
    normalize_day_shape,
)


def _find_preset(key: str) -> Optional[dict]:
    return next((p for p in PROJECT_PRESETS if p["key"] == key), None)


def _slugify_key(value: str, fallback: str = "use_case") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")
    return slug or fallback


def _unique_use_case_key(state: PlannerState, base: str) -> str:
    existing = {str(d.get("key", "")) for d in get_use_case_defs(state)}
    key = _slugify_key(base)
    if key not in existing:
        return key
    i = 2
    while f"{key}_{i}" in existing:
        i += 1
    return f"{key}_{i}"


def project_scale_config(state: PlannerState, proj: Project) -> dict[str, Any]:
    preset = _find_use_case_def(state, getattr(proj, "kind_key", "custom"))
    kind = preset.get("scale_kind") if preset else getattr(proj, "scale_kind", {})
    kind = _normalize_scale_kind({"scale_kind": kind})
    value = getattr(proj, "scale_value", None)
    if value is None:
        value = tokens_to_scale_value(getattr(proj, "tokens_day", 0.0), kind)
    max_value = max(float(kind["max"]), float(value or 0.0))
    return {
        **kind,
        "value": float(value or 0.0),
        "display_value": format_scale_value(float(value or 0.0), kind),
        "decimals": scale_decimals(kind),
        "max": max_value,
        "model_label": SCALE_MODELS.get(kind["model"], SCALE_MODELS["custom"]),
    }


def _bounded_def_value(field_name: str, value: float) -> float:
    return _bounded_project_value(field_name, value)


def _coerce_requires(value: Any) -> tuple[str, ...]:
    values: tuple[str, ...] | list[str] | set[str] | frozenset[str]
    if isinstance(value, str):
        values = (value,)
    elif value is None:
        values = ()
    elif isinstance(value, (list, tuple, set, frozenset)) and all(
        isinstance(c, str) for c in value
    ):
        values = value
    else:
        raise ValueError("requires must be a string or a collection of capability strings.")
    return tuple(c for c in values if c in ALLOWED_CAPABILITIES)


def _normalize_use_case_def(raw: dict[str, Any], fallback_key: str | None = None) -> dict[str, Any]:
    base_key = str(raw.get("key") or fallback_key or raw.get("name") or "use_case")
    name = str(raw.get("name") or base_key.replace("_", " ").title()).strip()[:80] or "Use case"
    in_pre = str(raw.get("in_pre", "Chat"))
    out_pre = str(raw.get("out_pre", "Chat"))
    preset_fallback = _find_preset(_slugify_key(base_key))
    prefix_default = (
        float(preset_fallback.get("prefix_hit_rate", 0.0))
        if preset_fallback is not None
        else float(USE_CASE_PREFIX_HIT_RATES.get(_slugify_key(base_key), 0.0))
    )
    has_scale_metadata = "scale_kind" in raw or any(
        key in raw
        for key in (
            "scale_model",
            "scale_label",
            "scale_unit",
            "scale_formula",
            "scale_token_multiplier",
        )
    )
    scale_source = raw if has_scale_metadata or preset_fallback is None else preset_fallback
    scale_kind = _normalize_scale_kind(scale_source)
    raw_tokens_day = _bounded_def_value("tokens_day", _payload_float(raw, "tokens_day", 500e6))
    scale_payload = raw["scale"] if isinstance(raw.get("scale"), dict) else {}
    scale_value = _payload_optional_float(raw, "scale_value")
    if scale_value is None:
        scale_value = _payload_optional_float(scale_payload, "value")
    if scale_value is None:
        scale_value = tokens_to_scale_value(raw_tokens_day, scale_kind)
    scale_kind["max"] = max(float(scale_kind["max"]), float(scale_value))
    return {
        "key": _slugify_key(base_key),
        "name": name,
        "difficulty": _bounded_def_value("difficulty", _payload_float(raw, "difficulty", 0.3)),
        "tokens_day": _bounded_def_value(
            "tokens_day", scale_value_to_tokens(scale_value, scale_kind)
        ),
        "scale_value": max(0.0, float(scale_value)),
        "scale_kind": scale_kind,
        "wtp_per_m": _bounded_def_value("wtp_per_m", _payload_float(raw, "wtp_per_m", 1.0)),
        "workload_kind": normalize_workload_kind(raw.get("workload_kind", "llm")),
        "task_primitive": normalize_task_primitive(raw.get("task_primitive")),
        "questions_per_request": normalize_task_count(raw.get("questions_per_request")),
        "options_per_question": max(2, normalize_task_count(raw.get("options_per_question"), 4)),
        "requires": _coerce_requires(raw.get("requires", ())),
        "min_success_rate": _bounded_def_value(
            "min_success_rate", _payload_float(raw, "min_success_rate", 0.85)
        ),
        "quality_floor": _bounded_def_value(
            "quality_floor", _payload_float(raw, "quality_floor", 0.0)
        ),
        "quality_domain": normalize_quality_domain(
            raw.get(
                "quality_domain",
                preset_fallback.get("quality_domain", "general")
                if preset_fallback is not None
                else "general",
            )
        ),
        "quality_weights": normalize_quality_weights(
            raw.get(
                "quality_weights",
                preset_fallback.get("quality_weights") if preset_fallback is not None else None,
            ),
            raw.get(
                "quality_domain",
                preset_fallback.get("quality_domain", "general")
                if preset_fallback is not None
                else "general",
            ),
        ),
        "batch_eligible": bool(raw.get("batch_eligible", False)),
        "latent_jobs_day": _bounded_def_value(
            "latent_jobs_day", _payload_float(raw, "latent_jobs_day", 0.0)
        ),
        "unlock_price_per_m": _bounded_def_value(
            "unlock_price_per_m", _payload_float(raw, "unlock_price_per_m", 0.0)
        ),
        "prefix_hit_rate": min(
            max(_payload_float(raw, "prefix_hit_rate", prefix_default), 0.0), 1.0
        ),
        "in_pre": in_pre if in_pre in DIST_PRESETS else "Chat",
        "out_pre": out_pre if out_pre in DIST_PRESETS else "Chat",
        "scale_hint": str(raw.get("scale_hint", "")).strip()[:240],
    }


# Normalization is idempotent but not cheap: templates resolve use-case defs
# hundreds of times per render, and re-normalizing the whole library per lookup
# dominated request time. _UCD_CACHE_ATTR holds (normalized_list, key_index) and
# is only trusted while it still points at the exact list on the state, so
# replacing state.use_case_defs invalidates it implicitly. Mutating a def in
# place does not, so those call sites invalidate explicitly.
# The attribute is deliberately not a dataclass field: asdict() must not carry
# it into snapshots or exported scenarios.
_UCD_CACHE_ATTR = "_use_case_defs_cache"


def invalidate_use_case_defs(state: PlannerState) -> None:
    """Force the next use-case def read to re-normalize."""
    try:
        delattr(state, _UCD_CACHE_ATTR)
    except AttributeError:
        pass


def _use_case_def_index(state: PlannerState) -> dict[str, dict[str, Any]]:
    cached = getattr(state, _UCD_CACHE_ATTR, None)
    if cached is not None and cached[0] is state.use_case_defs:
        return cached[1]
    normalize_use_case_defs(state)
    return getattr(state, _UCD_CACHE_ATTR)[1]


def normalize_use_case_defs(state: PlannerState):
    cached = getattr(state, _UCD_CACHE_ATTR, None)
    if cached is not None and cached[0] is state.use_case_defs:
        return

    raw_defs = getattr(state, "use_case_defs", None)
    if not isinstance(raw_defs, list) or not raw_defs:
        raw_defs = copy.deepcopy(PROJECT_PRESETS)

    normalized = []
    seen = set()
    for idx, raw in enumerate(raw_defs):
        if not isinstance(raw, dict):
            continue
        item = _normalize_use_case_def(raw, fallback_key=f"use_case_{idx + 1}")
        base_key = item["key"]
        if base_key in seen:
            i = 2
            while f"{base_key}_{i}" in seen:
                i += 1
            item["key"] = f"{base_key}_{i}"
        seen.add(item["key"])
        normalized.append(item)

    state.use_case_defs = normalized or copy.deepcopy(PROJECT_PRESETS)
    setattr(
        state,
        _UCD_CACHE_ATTR,
        (state.use_case_defs, {d["key"]: d for d in state.use_case_defs}),
    )


def get_use_case_defs(state: PlannerState) -> list[dict[str, Any]]:
    normalize_use_case_defs(state)
    return state.use_case_defs


def _find_use_case_def(state: PlannerState, key: str) -> Optional[dict[str, Any]]:
    return _use_case_def_index(state).get(key)


def _apply_preset_definition(proj: Project, preset: dict, preserve_scale: bool = True):
    old_kind = getattr(proj, "kind_key", "custom")
    tokens_day = proj.tokens_day
    scale_value = getattr(proj, "scale_value", None)
    latent_jobs_day = proj.latent_jobs_day
    scale_kind = _normalize_scale_kind(preset)

    proj.kind_key = str(preset["key"])
    proj.name = str(preset["name"])
    proj.difficulty = float(preset["difficulty"])
    proj.wtp_per_m = float(preset["wtp_per_m"])
    proj.scale_kind = copy.deepcopy(scale_kind)
    proj.workload_kind = normalize_workload_kind(preset.get("workload_kind"))
    proj.task_primitive = normalize_task_primitive(preset.get("task_primitive"))
    proj.questions_per_request = normalize_task_count(preset.get("questions_per_request"))
    proj.options_per_question = max(2, normalize_task_count(preset.get("options_per_question"), 4))
    # When the demand arrives is the row's own choice (the "When" column). The
    # definition only seeds it when the row takes this kind, so re-syncing
    # definitions on every request does not undo the user's pick.
    if old_kind != preset["key"]:
        proj.batch_eligible = bool(preset.get("batch_eligible", False))
        proj.day_shape = normalize_day_shape(preset.get("day_shape", DEFAULT_DAY_SHAPE))
    proj.requires = frozenset(preset.get("requires", ()))
    proj.min_success_rate = float(preset.get("min_success_rate", 0.85))
    proj.quality_floor = float(preset.get("quality_floor", 0.0))
    proj.quality_domain = normalize_quality_domain(preset.get("quality_domain", "general"))
    proj.quality_weights = normalize_quality_weights(
        preset.get("quality_weights"),
        proj.quality_domain,
    )
    proj.unlock_price_per_m = float(preset.get("unlock_price_per_m", 0.0))
    proj.prefix_hit_rate = min(max(float(preset.get("prefix_hit_rate", 0.0)), 0.0), 1.0)
    proj.in_pre = str(preset.get("in_pre", "Chat"))
    proj.out_pre = str(preset.get("out_pre", "Chat"))
    if preserve_scale:
        if old_kind == preset["key"] and scale_value is not None:
            proj.scale_value = max(0.0, float(scale_value))
        else:
            proj.scale_value = tokens_to_scale_value(tokens_day, scale_kind)
        proj.tokens_day = scale_value_to_tokens(proj.scale_value, scale_kind)
        proj.latent_jobs_day = latent_jobs_day
    else:
        proj.scale_value = float(
            preset.get(
                "scale_value",
                tokens_to_scale_value(preset.get("tokens_day", tokens_day), scale_kind),
            )
        )
        proj.tokens_day = scale_value_to_tokens(proj.scale_value, scale_kind)
        proj.latent_jobs_day = float(preset.get("latent_jobs_day", latent_jobs_day))
    proj.__post_init__()


def _add_project_from_preset(state: PlannerState, preset_key: str) -> Optional[Project]:
    preset = _find_use_case_def(state, preset_key)
    if preset is None:
        return None
    scale_kind = _normalize_scale_kind(preset)
    scale_value = float(
        preset.get(
            "scale_value", tokens_to_scale_value(preset.get("tokens_day", 500e6), scale_kind)
        )
    )
    proj = Project(
        uid=_next_uid(),
        name=preset["name"],
        difficulty=float(preset["difficulty"]),
        tokens_day=scale_value_to_tokens(scale_value, scale_kind),
        wtp_per_m=float(preset["wtp_per_m"]),
        scale_value=scale_value,
        scale_kind=copy.deepcopy(scale_kind),
        kind_key=str(preset["key"]),
        workload_kind=normalize_workload_kind(preset.get("workload_kind")),
        task_primitive=normalize_task_primitive(preset.get("task_primitive")),
        questions_per_request=normalize_task_count(preset.get("questions_per_request")),
        options_per_question=max(2, normalize_task_count(preset.get("options_per_question"), 4)),
        batch_eligible=bool(preset.get("batch_eligible", False)),
        requires=frozenset(preset.get("requires", ())),
        min_success_rate=float(preset.get("min_success_rate", 0.85)),
        quality_floor=float(preset.get("quality_floor", 0.0)),
        quality_domain=normalize_quality_domain(preset.get("quality_domain", "general")),
        quality_weights=normalize_quality_weights(
            preset.get("quality_weights"),
            preset.get("quality_domain", "general"),
        ),
        latent_jobs_day=float(preset.get("latent_jobs_day", 0.0)),
        unlock_price_per_m=float(preset.get("unlock_price_per_m", 0.0)),
        prefix_hit_rate=float(preset.get("prefix_hit_rate", 0.0)),
        in_pre=str(preset.get("in_pre", "Chat")),
        out_pre=str(preset.get("out_pre", "Chat")),
    )
    state.projects.append(proj)
    _sync_aggregate_distribution(state)
    return proj


@bumps_revision
def add_project(state: PlannerState, preset_key: Optional[str] = None) -> Project:
    if preset_key:
        proj = _add_project_from_preset(state, preset_key)
        if proj is not None:
            return proj
    # Fallback blank project
    scale_kind = copy.deepcopy(DEFAULT_SCALE_KIND)
    proj = Project(
        uid=_next_uid(),
        name="New use case",
        difficulty=0.3,
        tokens_day=500e6,
        wtp_per_m=1.0,
        scale_value=tokens_to_scale_value(500e6, scale_kind),
        scale_kind=scale_kind,
        kind_key="custom",
        batch_eligible=False,
        requires=frozenset(),
        min_success_rate=0.85,
        quality_floor=0.0,
        quality_domain="general",
        quality_weights={"general": 1.0},
        latent_jobs_day=0.0,
        unlock_price_per_m=0.0,
        prefix_hit_rate=0.0,
        in_pre="Chat",
        out_pre="Chat",
    )
    state.projects.append(proj)
    _sync_aggregate_distribution(state)
    return proj


@bumps_revision
def set_project_kind(state: PlannerState, project_uid: int, kind_key: str):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    if kind_key == "custom":
        proj.kind_key = "custom"
        return
    preset = _find_use_case_def(state, kind_key)
    if preset is None:
        return
    _apply_preset_definition(proj, preset, preserve_scale=True)
    _sync_aggregate_distribution(state)


@bumps_revision
def remove_project(state: PlannerState, project_uid: int):
    state.projects = [p for p in state.projects if p.uid != project_uid]
    _sync_aggregate_distribution(state)


@bumps_revision
def set_project_field(state: PlannerState, project_uid: int, field_name: str, value: float):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    bounds = PROJECT_FIELD_BOUNDS.get(field_name)
    if not bounds:
        return
    lo, hi = bounds
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite.")
    if (
        field_name not in {"tokens_day", "latent_jobs_day"}
        and _find_use_case_def(state, proj.kind_key) is not None
    ):
        proj.kind_key = "custom"
    setattr(proj, field_name, min(max(numeric, lo), hi))
    if field_name == "tokens_day":
        proj.scale_value = tokens_to_scale_value(proj.tokens_day, getattr(proj, "scale_kind", {}))
        _sync_aggregate_distribution(state)


@bumps_revision
def set_project_scale_value(state: PlannerState, project_uid: int, value: float):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    # Validate before touching the project: a half-applied edit would leave a
    # non-finite scale on the state and fail every later request for the scope.
    numeric = float(value or 0.0)
    if not math.isfinite(numeric):
        raise ValueError("scale_value must be finite.")
    scale_config = project_scale_config(state, proj)
    scale_kind = {
        k: scale_config[k]
        for k in ("model", "label", "unit", "token_multiplier", "min", "max", "step", "formula")
    }
    tokens_day = _bounded_project_value(
        "tokens_day", scale_value_to_tokens(max(0.0, numeric), scale_kind)
    )
    proj.scale_kind = scale_kind
    proj.tokens_day = tokens_day
    proj.scale_value = tokens_to_scale_value(tokens_day, scale_kind)
    _sync_aggregate_distribution(state)


@bumps_revision
def set_project_dist_preset(state: PlannerState, project_uid: int, kind: str, preset_key: str):
    proj = state.find_project(project_uid)
    if proj is None or preset_key not in DIST_PRESETS:
        return
    proj.kind_key = "custom"
    if kind == "in":
        proj.in_pre = preset_key
    elif kind == "out":
        proj.out_pre = preset_key
    _sync_aggregate_distribution(state)


@bumps_revision
def set_project_name(state: PlannerState, project_uid: int, name: str):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    proj.kind_key = "custom"
    proj.name = (name or "").strip()[:60] or proj.name


@bumps_revision
def set_project_batch_eligible(state: PlannerState, project_uid: int, value: bool):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    proj.batch_eligible = bool(value)


@bumps_revision
def set_project_capability(state: PlannerState, project_uid: int, capability: str, required: bool):
    proj = state.find_project(project_uid)
    if proj is None or capability not in ALLOWED_CAPABILITIES:
        return
    proj.kind_key = "custom"
    if required:
        proj.requires = proj.requires | {capability}
    else:
        proj.requires = proj.requires - {capability}


def _sync_projects_from_use_case_defs(state: PlannerState):
    for proj in state.projects:
        if getattr(proj, "kind_key", "custom") == "custom":
            continue
        preset = _find_use_case_def(state, proj.kind_key)
        if preset is None:
            proj.kind_key = "custom"
            continue
        _apply_preset_definition(proj, preset, preserve_scale=True)
    _sync_aggregate_distribution(state)


@bumps_revision
def add_use_case_def(state: PlannerState) -> dict[str, Any]:
    key = _unique_use_case_key(state, "new_use_case")
    item = _normalize_use_case_def(
        {
            "key": key,
            "name": "New use case",
            "difficulty": 0.3,
            "tokens_day": 500e6,
            "scale_value": 500,
            "scale_kind": copy.deepcopy(DEFAULT_SCALE_KIND),
            "wtp_per_m": 1.0,
            "requires": (),
            "min_success_rate": 0.85,
            "quality_floor": 0.0,
            "quality_domain": "general",
            "quality_weights": {"general": 1.0},
            "batch_eligible": False,
            "latent_jobs_day": 0.0,
            "unlock_price_per_m": 0.0,
            "prefix_hit_rate": 0.0,
            "in_pre": "Chat",
            "out_pre": "Chat",
            "scale_hint": "Set this from the organization's real usage driver.",
        }
    )
    # Appending mutates the list in place, so the cached index would miss the
    # new key without an explicit invalidation.
    state.use_case_defs.append(item)
    invalidate_use_case_defs(state)
    return item


@bumps_revision
def remove_use_case_def(state: PlannerState, key: str):
    get_use_case_defs(state)
    state.use_case_defs = [d for d in state.use_case_defs if d["key"] != key]
    for proj in state.projects:
        if getattr(proj, "kind_key", "custom") == key:
            proj.kind_key = "custom"


def _set_use_case_scale_kind_field(item: dict[str, Any], field_name: str, value: Any):
    scale_kind = _normalize_scale_kind(item)
    if field_name == "scale_model":
        model = str(value or "").strip()
        scale_kind["model"] = model if model in SCALE_MODELS else "custom"
    elif field_name == "scale_label":
        scale_kind["label"] = str(value or "").strip()[:48] or scale_kind["label"]
    elif field_name == "scale_unit":
        scale_kind["unit"] = str(value or "").strip()[:48] or scale_kind["unit"]
    elif field_name == "scale_formula":
        scale_kind["formula"] = str(value or "").strip()[:180] or scale_kind["formula"]
    elif field_name == "scale_token_multiplier":
        scale_kind["token_multiplier"] = max(1e-9, float(value or scale_kind["token_multiplier"]))
    elif field_name == "scale_max":
        scale_kind["max"] = max(
            float(value or scale_kind["max"]), float(scale_kind["min"]) + float(scale_kind["step"])
        )
    elif field_name == "scale_step":
        scale_kind["step"] = max(1e-9, float(value or scale_kind["step"]))
    else:
        return
    item["scale_kind"] = scale_kind
    item["tokens_day"] = _bounded_def_value(
        "tokens_day",
        scale_value_to_tokens(float(item.get("scale_value", 0.0)), scale_kind),
    )


@bumps_revision
def set_use_case_def_field(state: PlannerState, key: str, field_name: str, value: Any):
    item = _find_use_case_def(state, key)
    if item is None:
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite.")
    # The definition is edited in place, so restore it if a later bound check
    # rejects the edit; a half-applied definition would poison every project
    # that follows it.
    snapshot = copy.deepcopy(item)
    try:
        _edit_use_case_def(state, item, key, field_name, value)
    except Exception:
        item.clear()
        item.update(snapshot)
        invalidate_use_case_defs(state)
        raise


def _edit_use_case_def(
    state: PlannerState, item: dict[str, Any], key: str, field_name: str, value: Any
) -> None:
    if field_name == "name":
        item["name"] = str(value or "").strip()[:80] or item["name"]
    elif field_name == "scale_hint":
        item["scale_hint"] = str(value or "").strip()[:240]
    elif field_name == "scale_value":
        item["scale_value"] = max(0.0, float(value or 0.0))
        item["tokens_day"] = _bounded_def_value(
            "tokens_day", scale_value_to_tokens(item["scale_value"], item.get("scale_kind", {}))
        )
    elif field_name in {
        "scale_model",
        "scale_label",
        "scale_unit",
        "scale_formula",
        "scale_token_multiplier",
        "scale_max",
        "scale_step",
    }:
        _set_use_case_scale_kind_field(item, field_name, value)
    elif field_name == "batch_eligible":
        item["batch_eligible"] = bool(value)
        # An explicit library edit is pushed to the rows of that kind.
        for proj in state.projects:
            if getattr(proj, "kind_key", "custom") == key:
                proj.batch_eligible = bool(value)
    elif field_name == "task_primitive":
        item[field_name] = normalize_task_primitive(value)
    elif field_name in {"questions_per_request", "options_per_question"}:
        item[field_name] = max(
            2 if field_name == "options_per_question" else 1, normalize_task_count(value)
        )
    elif field_name == "workload_kind":
        item["workload_kind"] = normalize_workload_kind(value)
    elif field_name == "quality_domain":
        item["quality_domain"] = normalize_quality_domain(value)
        item["quality_weights"] = {item["quality_domain"]: 1.0}
    elif field_name.startswith("quality_weight_"):
        domain = field_name.removeprefix("quality_weight_")
        if domain not in QUALITY_DOMAINS:
            return
        target = min(max(0.0, float(value or 0.0)), 1.0)
        weights = normalize_quality_weights(
            item.get("quality_weights"),
            item.get("quality_domain", "general"),
        )
        others = {key: weight for key, weight in weights.items() if key != domain}
        other_total = sum(others.values())
        if target >= 1.0 or other_total <= 0:
            weights = {domain: 1.0}
        else:
            scale = (1.0 - target) / other_total
            weights = {key: weight * scale for key, weight in others.items()}
            if target > 0:
                weights[domain] = target
        item["quality_weights"] = normalize_quality_weights(
            weights, item.get("quality_domain", "general")
        )
        item["quality_domain"] = max(item["quality_weights"], key=item["quality_weights"].get)
    elif field_name in PROJECT_FIELD_BOUNDS:
        item[field_name] = _bounded_def_value(field_name, float(value or 0.0))
        if field_name == "tokens_day":
            item["scale_value"] = tokens_to_scale_value(
                item["tokens_day"], item.get("scale_kind", {})
            )
    elif field_name == "in_pre" and value in DIST_PRESETS:
        item["in_pre"] = str(value)
    elif field_name == "out_pre" and value in DIST_PRESETS:
        item["out_pre"] = str(value)
    else:
        return
    # The def was edited in place, so re-normalize before syncing projects: a
    # raised scale_value has to widen scale_kind["max"] first.
    invalidate_use_case_defs(state)
    _sync_projects_from_use_case_defs(state)


@bumps_revision
def set_use_case_def_capability(state: PlannerState, key: str, capability: str, required: bool):
    item = _find_use_case_def(state, key)
    if item is None or capability not in ALLOWED_CAPABILITIES:
        return
    caps = set(item.get("requires", ()))
    if required:
        caps.add(capability)
    else:
        caps.discard(capability)
    item["requires"] = tuple(c for c in MODEL_CAPABILITIES if c in caps)
    invalidate_use_case_defs(state)
    _sync_projects_from_use_case_defs(state)


def _infer_project_kind(state: PlannerState, proj: Project) -> str:
    current = getattr(proj, "kind_key", "custom")
    if current == "custom" or _find_use_case_def(state, current) is not None:
        return current
    for preset in get_use_case_defs(state):
        if getattr(proj, "name", "") == preset["name"]:
            return str(preset["key"])
    return "custom"


def normalize_projects(state: PlannerState):
    normalize_use_case_defs(state)
    for proj in state.projects:
        proj.kind_key = _infer_project_kind(state, proj)
        preset = _find_use_case_def(state, proj.kind_key) if proj.kind_key != "custom" else None
        if preset is not None:
            _apply_preset_definition(proj, preset, preserve_scale=True)
        else:
            proj.scale_kind = _normalize_scale_kind({"scale_kind": getattr(proj, "scale_kind", {})})
            if proj.scale_value is None:
                proj.scale_value = tokens_to_scale_value(
                    getattr(proj, "tokens_day", 0.0), proj.scale_kind
                )
            else:
                proj.scale_value = max(0.0, float(proj.scale_value))
                proj.tokens_day = scale_value_to_tokens(proj.scale_value, proj.scale_kind)
        if not isinstance(proj.requires, frozenset):
            proj.requires = frozenset(c for c in (proj.requires or ()) if c in ALLOWED_CAPABILITIES)
        if proj.in_pre not in DIST_PRESETS:
            proj.in_pre = "Chat"
        if proj.out_pre not in DIST_PRESETS:
            proj.out_pre = "Chat"
        proj.difficulty = _bounded_project_value("difficulty", getattr(proj, "difficulty", 0.3))
        proj.tokens_day = _bounded_project_value("tokens_day", getattr(proj, "tokens_day", 0.0))
        proj.scale_value = tokens_to_scale_value(proj.tokens_day, getattr(proj, "scale_kind", {}))
        proj.wtp_per_m = _bounded_project_value("wtp_per_m", getattr(proj, "wtp_per_m", 1.0))
        proj.min_success_rate = _bounded_project_value(
            "min_success_rate", getattr(proj, "min_success_rate", 0.85)
        )
        proj.quality_floor = _bounded_project_value(
            "quality_floor", getattr(proj, "quality_floor", 0.0)
        )
        proj.quality_domain = normalize_quality_domain(getattr(proj, "quality_domain", "general"))
        proj.quality_weights = normalize_quality_weights(
            getattr(proj, "quality_weights", None),
            proj.quality_domain,
        )
        proj.quality_domain = max(proj.quality_weights, key=proj.quality_weights.__getitem__)
        proj.prefix_hit_rate = min(max(float(getattr(proj, "prefix_hit_rate", 0.0)), 0.0), 1.0)
        proj.latent_jobs_day = _bounded_project_value(
            "latent_jobs_day", getattr(proj, "latent_jobs_day", 0.0)
        )
        proj.unlock_price_per_m = _bounded_project_value(
            "unlock_price_per_m", getattr(proj, "unlock_price_per_m", 0.0)
        )
    _sync_aggregate_distribution(state)


BATCH_PATTERN = "batch"


@bumps_revision
def set_project_day_shape(state: PlannerState, project_uid: int, value: str):
    """Set when a use case's demand arrives: a day shape, or "batch" (any free hour)."""
    proj = state.find_project(project_uid)
    if proj is None:
        return
    if value == BATCH_PATTERN:
        proj.batch_eligible = True
    elif value in ALLOWED_DAY_SHAPES:
        proj.batch_eligible = False
        proj.day_shape = value


@bumps_revision
def set_project_scale_locked(state: PlannerState, project_uid: int, locked: bool):
    """Lock or unlock a use case's volume without changing the number shown.

    Unlocked volumes are stored at the reference company size; the effective value is
    stored x multiplier. Converting on toggle keeps what the user sees continuous.
    """
    project = next((p for p in state.projects if p.uid == project_uid), None)
    if project is None or bool(locked) == project.scale_locked:
        return
    multiplier = demand_multiplier(state)
    if multiplier <= 0:
        return
    shown = float(project.scale_value or 0.0) * (1.0 if project.scale_locked else multiplier)
    project.scale_locked = bool(locked)
    base = shown if project.scale_locked else shown / multiplier
    project.scale_value = base
    project.tokens_day = scale_value_to_tokens(base, project.scale_kind)
