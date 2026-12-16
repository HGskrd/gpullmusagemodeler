"""Engine market results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from domain.configuration import PlannerState
from domain.project import Project


@dataclass(frozen=True)
class DemandFates:
    """Portfolio demand outcomes, with useful-token units made explicit."""

    total_tokens_day: float
    served_tokens_day: float
    spilled_tokens_day: float
    leaked_tokens_day: float
    destroyed_tokens_day: float

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "DemandFates":
        return cls(
            total_tokens_day=row["total_tokens"],
            served_tokens_day=row["served_tokens"],
            spilled_tokens_day=row["spilled_tokens"],
            leaked_tokens_day=row["leaked_tokens"],
            destroyed_tokens_day=row["destroyed_tokens"],
        )

    def to_dict(self) -> dict[str, float]:
        total = self.total_tokens_day
        return {
            "total_tokens": total,
            "served_tokens": self.served_tokens_day,
            "spilled_tokens": self.spilled_tokens_day,
            "leaked_tokens": self.leaked_tokens_day,
            "destroyed_tokens": self.destroyed_tokens_day,
            "served_pct": (self.served_tokens_day / total * 100.0) if total > 0 else 0.0,
            "spilled_pct": (self.spilled_tokens_day / total * 100.0) if total > 0 else 0.0,
            "leaked_pct": (self.leaked_tokens_day / total * 100.0) if total > 0 else 0.0,
            "destroyed_pct": (self.destroyed_tokens_day / total * 100.0) if total > 0 else 0.0,
        }


@dataclass(frozen=True)
class ProjectOutcome:
    """Typed units for one project while retaining its compatibility payload."""

    name: str
    demand_tokens_day: float
    served_tokens_day: float
    spilled_tokens_day: float
    leaked_tokens_day: float
    destroyed_tokens_day: float
    internal_cost_usd_day: float
    value_served_usd_day: float
    margin_usd_day: float
    co2_gco2_day: float
    _payload: dict[str, Any] = field(repr=False, compare=False)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "ProjectOutcome":
        return cls(
            name=row["name"],
            demand_tokens_day=row["tokens_day"],
            served_tokens_day=row["served"],
            spilled_tokens_day=row["spilled"],
            leaked_tokens_day=row["leaked"],
            destroyed_tokens_day=row["destroyed"],
            internal_cost_usd_day=row["internal_cost_day"],
            value_served_usd_day=row["value_served"],
            margin_usd_day=row["margin_day"],
            co2_gco2_day=row["co2_kg_day"] * 1000.0,
            _payload=row,
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(self._payload)


@dataclass(frozen=True)
class ModelUtilization:
    """Typed capacity, cost, and environmental result for one deployment."""

    name: str
    capacity_tokens_day: float
    served_tokens_day: float
    utilization_fraction: float
    internal_usd_per_million_tokens: float
    gpu_cost_usd_day: float
    co2_gco2_day: float
    _payload: dict[str, Any] = field(repr=False, compare=False)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "ModelUtilization":
        return cls(
            name=row["name"],
            capacity_tokens_day=row["daily_tokens_cap"],
            served_tokens_day=row["served_tokens"],
            utilization_fraction=row["utilization"],
            internal_usd_per_million_tokens=row["internal_pm"],
            gpu_cost_usd_day=row["gpu_cost_day"],
            co2_gco2_day=row["co2_kg_day"] * 1000.0,
            _payload=row,
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(self._payload)


@dataclass(frozen=True)
class ProjectionResult:
    """Typed economics result with a lossless legacy-dict adapter."""

    projects: tuple[ProjectOutcome, ...]
    models: tuple[ModelUtilization, ...]
    fates: DemandFates
    value_served_usd_day: float
    value_cloud_usd_day: float
    value_destroyed_usd_day: float
    cost_usd_day: float
    margin_usd_day: float
    co2_gco2_day: float
    _payload: dict[str, Any] = field(repr=False, compare=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ProjectionResult":
        return cls(
            projects=tuple(ProjectOutcome.from_dict(row) for row in payload["projects"]),
            models=tuple(ModelUtilization.from_dict(row) for row in payload["models"]),
            fates=DemandFates.from_dict(payload["fates"]),
            value_served_usd_day=payload["value_served_day"],
            value_cloud_usd_day=payload["value_cloud_day"],
            value_destroyed_usd_day=payload["value_destroyed_day"],
            cost_usd_day=payload["cost_day"],
            margin_usd_day=payload["margin_day"],
            co2_gco2_day=payload["co2_kg_day_total"] * 1000.0,
            _payload=payload,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self._payload)
        payload["projects"] = [project.to_dict() for project in self.projects]
        payload["models"] = [model.to_dict() for model in self.models]
        payload["fates"] = self.fates.to_dict()
        return payload


@dataclass(frozen=True)
class _ProjectionContext:
    state: PlannerState
    profile: dict[str, Any]
    prefix_hit_rate: float
    corpo_cloud: str
    day_shape: dict[str, Any]
    peak_factor: float
    batch_share: float
    night_batching: bool
    peak_factor_eff: float
    supply: tuple[dict[str, Any], ...]
    projects: tuple[Project, ...]
    projects_sorted: tuple[Project, ...] = ()
    project_outcomes: tuple[ProjectOutcome, ...] = ()
    model_utilizations: tuple[ModelUtilization, ...] = ()
    fates: DemandFates | None = None
    metrics: dict[str, float] = field(default_factory=dict)
