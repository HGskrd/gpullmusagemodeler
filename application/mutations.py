"""Apply planner edits and coordinate retuning outside request handlers."""

from typing import Callable, Concatenate, ParamSpec

from data import (
    EMBEDDING_DOC_PRESETS,
    TASK_PRESETS,
    aa_intelligence_to_quality,
)
from domain.bounds import EFFICIENCY_SETTING_BOUNDS, INTEGER_SETTING_BOUNDS
from domain.configuration import PlannerState
from domain.demand import (
    project_demand_multiplier,
)
from domain.projects import (
    add_project,
    get_use_case_defs,
    set_project_batch_eligible,
    set_project_capability,
    set_project_dist_preset,
    set_project_field,
    set_project_kind,
    set_project_name,
    set_project_scale_value,
)
from domain.workloads import set_dist_preset
from engine.placement.strategies import retune_models

Args = ParamSpec("Args")


def apply_and_retune(
    state: PlannerState,
    edit: Callable[Concatenate[PlannerState, Args], object],
    *args: Args.args,
    **kwargs: Args.kwargs,
) -> None:
    edit(state, *args, **kwargs)
    retune_models(state, preserve_existing=False)


def set_setting(state: PlannerState, key: str, value: float) -> None:
    bounds = {
        **EFFICIENCY_SETTING_BOUNDS,
        **INTEGER_SETTING_BOUNDS,
        "mu": (0.5, 0.98),
        "profiled_non_kv_gb": (0, 4096),
    }.get(key)
    if bounds is None or not bounds[0] <= value <= bounds[1]:
        raise ValueError("Invalid planner setting.")
    setattr(state, key, value)
    retune_models(state, preserve_existing=False)


def add_all_projects(s):
    for preset in get_use_case_defs(s):
        add_project(s, str(preset["key"]))
    retune_models(s, preserve_existing=False)


def change_project(s, uid, field_name, raw_value, cap_name):
    if field_name == "kind":
        set_project_kind(s, uid, raw_value)
        retune_models(s, preserve_existing=False)
    elif field_name == "name":
        set_project_name(s, uid, raw_value)
    elif field_name == "batch_eligible":
        set_project_batch_eligible(s, uid, raw_value in ("on", "true", "1"))
    elif field_name == "tokens_day_m":
        # slider gives millions of tokens/day; persist in tokens/day
        set_project_field(s, uid, "tokens_day", float(raw_value or 0.0) * 1e6)
        retune_models(s, preserve_existing=False)
    elif field_name == "scale_value":
        # The scale input shows grouped digits ("5,000,000") and, for unlocked use
        # cases, the value at the current company size; store it at the reference size.
        typed = float(str(raw_value or 0).replace(",", "").strip() or 0)
        project = next((p for p in s.projects if p.uid == uid), None)
        multiplier = project_demand_multiplier(s, project) if project is not None else 1.0
        set_project_scale_value(s, uid, typed / multiplier if multiplier > 0 else typed)
        retune_models(s, preserve_existing=False)
    elif field_name == "wtp_per_m_cents":
        # slider gives cents per M tokens; persist as $/M tokens
        set_project_field(s, uid, "wtp_per_m", float(raw_value or 0.0) / 100.0)
    elif field_name == "min_success_rate_pct":
        # slider gives whole-number percent; persist as 0..1 fraction
        set_project_field(s, uid, "min_success_rate", float(raw_value or 0.0) / 100.0)
    elif field_name == "quality_floor_pct":
        set_project_field(s, uid, "quality_floor", float(raw_value or 0.0) / 100.0)
    elif field_name == "difficulty_pct":
        # legacy: slider gave whole-number percent; persist as 0..1 fraction
        set_project_field(s, uid, "difficulty", float(raw_value or 0.0) / 100.0)
    elif field_name == "difficulty_aa_index":
        # UI uses the same published source scale as the model anchors.
        set_project_field(s, uid, "difficulty", aa_intelligence_to_quality(float(raw_value or 0.0)))
    elif field_name == "difficulty_elo":  # Legacy form payloads from pre-AA-index UI.
        elo = float(raw_value or 0.0)
        set_project_field(s, uid, "difficulty", max(0.0, min(1.0, elo / 3000.0)))
    elif field_name == "capability":
        # `cap` field carries the capability name; `value` is on/off
        set_project_capability(s, uid, cap_name, raw_value in ("on", "true", "1"))
    elif field_name == "latent_jobs_day_m":
        # slider gives millions of latent tokens/day; persist as tokens/day
        set_project_field(s, uid, "latent_jobs_day", float(raw_value or 0.0) * 1e6)
    elif field_name == "unlock_price_per_m_cents":
        # slider gives cents per M tokens; persist as $/M tokens
        set_project_field(s, uid, "unlock_price_per_m", float(raw_value or 0.0) / 100.0)
    elif field_name == "in_pre":
        set_project_dist_preset(s, uid, "in", raw_value)
        retune_models(s, preserve_existing=False)
    elif field_name == "out_pre":
        set_project_dist_preset(s, uid, "out", raw_value)
        retune_models(s, preserve_existing=False)
    elif field_name in (
        "tokens_day",
        "wtp_per_m",
        "difficulty",
        "min_success_rate",
        "quality_floor",
        "latent_jobs_day",
        "unlock_price_per_m",
    ):
        set_project_field(s, uid, field_name, float(raw_value or 0.0))
        if field_name == "tokens_day":
            retune_models(s, preserve_existing=False)


def apply_task_preset(s, key):
    if getattr(s, "mode", "") in ("embedding", "embedquality"):
        if key in EMBEDDING_DOC_PRESETS:
            apply_and_retune(s, set_dist_preset, "embedding_doc", key)
        return

    tp = TASK_PRESETS.get(key)
    if tp:
        s.task_il = tp["i"]
        s.task_ol = tp["o"]
        retune_models(s, preserve_existing=False)


def apply_task_length(s, kind, length):
    if kind == "in":
        s.task_il = length
    else:
        s.task_ol = length
    retune_models(s, preserve_existing=False)
