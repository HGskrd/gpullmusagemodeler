"""Domain demand."""

from __future__ import annotations

from domain.configuration import PlannerState
from domain.project import Project
from domain.revisions import bumps_revision

COMPANY_SIZE_REFERENCE = 100
COMPANY_SIZE_BOUNDS = (1, 10_000_000)
TECH_SAVVINESS_MULTIPLIERS = {"low": 0.5, "typical": 1.0, "high": 1.6}
TECH_SAVVINESS_LABELS = {"low": "Low", "typical": "Typical", "high": "High"}


def demand_multiplier(state: PlannerState) -> float:
    """Company size relative to the reference, times tech-savviness."""
    size = max(
        1, int(getattr(state, "company_size", COMPANY_SIZE_REFERENCE) or COMPANY_SIZE_REFERENCE)
    )
    savviness = TECH_SAVVINESS_MULTIPLIERS.get(getattr(state, "tech_savviness", "typical"), 1.0)
    return size / COMPANY_SIZE_REFERENCE * savviness


def project_demand_multiplier(state: PlannerState, project: Project) -> float:
    """1.0 for a locked (fixed-volume) use case, else the config's demand multiplier."""
    return 1.0 if getattr(project, "scale_locked", False) else demand_multiplier(state)


def effective_scale_value(state: PlannerState, project: Project) -> float:
    return float(project.scale_value or 0.0) * project_demand_multiplier(state, project)


@bumps_revision
def set_company_size(state: PlannerState, size: int):
    lo, hi = COMPANY_SIZE_BOUNDS
    state.company_size = min(max(int(size), lo), hi)


@bumps_revision
def set_tech_savviness(state: PlannerState, level: str):
    if level in TECH_SAVVINESS_MULTIPLIERS:
        state.tech_savviness = level


@bumps_revision
def set_cloud_enabled(state: PlannerState, enabled: bool):
    state.cloud_enabled = bool(enabled)


@bumps_revision
def set_price_driven_demand(state: PlannerState, enabled: bool):
    state.price_driven_demand = bool(enabled)
