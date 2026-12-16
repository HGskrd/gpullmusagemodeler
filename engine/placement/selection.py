"""Engine placement selection."""

from __future__ import annotations

from typing import Optional

from data import (
    MODELS,
    PRECISIONS,
    Model,
    effective_quality,
    model_profile_quality,
    model_profile_success_rate,
    required_quality,
)
from domain.assignments import ModelAssignment
from domain.configuration import PlannerState
from domain.identity import _next_uid
from domain.project import Project
from domain.settings import DEFAULT_AUTO_MODEL_STRATEGY, normalize_auto_strategy
from engine.inference.speculation import resolve_spec_runtime
from engine.inference.strategies import valid_strategies
from engine.placement.addition import plan_model_add
from engine.placement.eligibility import _active_project_demand, model_serves_project
from engine.placement.feasibility import workload_issue
from engine.placement.strategies import _choose_strategy


def _auto_assignment_demand(state: PlannerState, am: ModelAssignment) -> float:
    model = am.model
    demand = sum(
        _active_project_demand(project)
        for project in state.projects
        if model_serves_project(model, project)
    )
    return demand or model.quality * 1e6


def _auto_model_value(model: Model, projects: list[Project]) -> float:
    value = 0.0
    for project in projects:
        if not model_serves_project(model, project):
            continue
        sr = model_profile_success_rate(
            model,
            project.difficulty,
            getattr(project, "quality_weights", None),
            getattr(project, "quality_domain", "general"),
        )
        value += _active_project_demand(project) * max(0.0, float(project.wtp_per_m or 0.0)) * sr
    return value


def _auto_served_projects(model: Model, projects: list[Project]) -> list[Project]:
    return [project for project in projects if model_serves_project(model, project)]


def _auto_weighted_success(model: Model, projects: list[Project]) -> float:
    served = _auto_served_projects(model, projects)
    total = sum(_active_project_demand(project) for project in served)
    if total <= 0:
        return 0.0
    return (
        sum(
            _active_project_demand(project)
            * model_profile_success_rate(
                model,
                project.difficulty,
                getattr(project, "quality_weights", None),
                getattr(project, "quality_domain", "general"),
            )
            for project in served
        )
        / total
    )


def _auto_quality_margin(model: Model, projects: list[Project]) -> float:
    served = _auto_served_projects(model, projects)
    if not served:
        return 0.0
    return min(
        model_profile_success_rate(
            model,
            project.difficulty,
            getattr(project, "quality_weights", None),
            getattr(project, "quality_domain", "general"),
        )
        - float(project.min_success_rate)
        for project in served
    )


def _auto_covered_demand(model: Model, projects: list[Project]) -> float:
    return sum(
        _active_project_demand(project) for project in _auto_served_projects(model, projects)
    )


def _auto_portfolio_quality(model: Model, projects: list[Project]) -> float:
    weighted = [
        (
            _active_project_demand(project) * max(0.01, float(project.wtp_per_m or 0.0)),
            model_profile_quality(
                model,
                getattr(project, "quality_weights", None),
                getattr(project, "quality_domain", "general"),
            ),
        )
        for project in projects
    ]
    total = sum(weight for weight, _ in weighted)
    if total <= 0:
        return effective_quality(model)
    return sum(weight * quality for weight, quality in weighted) / total


def _auto_required_capability_count(projects: list[Project]) -> int:
    required: set[str] = set()
    for project in projects:
        required.update(getattr(project, "requires", frozenset()) or frozenset())
    return len(required)


def _auto_model_work_size(model: Model) -> float:
    return model.active_params / max(float(model.token_efficiency), 1e-6)


def _auto_model_kv_size(model: Model) -> float:
    return max(model.kv_layer_count, 1) * max(model.kv_heads, 1) * max(model.head_dim, 1)


def _auto_candidate_key(
    model: Model,
    projects: list[Project],
    gpu_count: int,
    prec: str,
    strategy: str,
) -> tuple:
    strategy = normalize_auto_strategy(strategy)
    value = _auto_model_value(model, projects)
    value_density = value / max(int(gpu_count or 0), 1)
    served = _auto_served_projects(model, projects)
    served_count = len(served)
    covered_demand = _auto_covered_demand(model, projects)
    weighted_success = _auto_weighted_success(model, served)
    quality_margin = _auto_quality_margin(model, served)
    quality = _auto_portfolio_quality(model, projects)
    work_size = _auto_model_work_size(model)
    kv_size = _auto_model_kv_size(model)
    prec_idx = PRECISIONS.index(prec) if prec in PRECISIONS else len(PRECISIONS)

    if strategy == "coverage":
        return (
            -served_count,
            -covered_demand,
            -_auto_required_capability_count(served),
            -value_density,
            -weighted_success,
            gpu_count,
            work_size,
            model.total_params,
            prec_idx,
            model.key,
        )
    if strategy == "quality":
        return (
            -quality,
            -weighted_success,
            -quality_margin,
            -value_density,
            gpu_count,
            work_size,
            model.total_params,
            prec_idx,
            model.key,
        )
    if strategy == "lean":
        return (
            gpu_count,
            work_size,
            model.total_params,
            -quality_margin,
            -weighted_success,
            -value_density,
            prec_idx,
            model.key,
        )
    if strategy == "throughput":
        return (
            work_size,
            kv_size,
            gpu_count,
            model.total_params,
            -value_density,
            -weighted_success,
            -quality,
            prec_idx,
            model.key,
        )

    return (
        -value_density,
        -value,
        -quality,
        work_size,
        gpu_count,
        model.total_params,
        prec_idx,
        model.key,
    )


def _seed_empty_auto_pools(state: PlannerState, projects: list[Project], strategy: str):
    for gp in state.gpus:
        if state.free_gpu_for_pool(gp.uid) <= 0:
            continue
        if any(am.gpu_uid == gp.uid for am in state.models):
            continue

        candidates = []
        for model in MODELS.values():
            if model.hidden or model.key in state.auto_excluded:
                continue
            value = _auto_model_value(model, projects)
            if value <= 0:
                continue
            placement = plan_model_add(state, model, automatic=True, pool=gp)
            if placement is None:
                continue
            candidates.append(
                (
                    _auto_candidate_key(
                        model, projects, placement.gpu_count, placement.precision, strategy
                    ),
                    placement,
                )
            )
        if candidates:
            _, selected = min(candidates, key=lambda row: row[0])
            selected.apply(state, auto_selected=True)


def _auto_assignment_growth_key(state: PlannerState, am: ModelAssignment, strategy: str) -> tuple:
    model = am.model
    demand = _auto_assignment_demand(state, am)
    served_projects = [
        project for project in state.projects if model_serves_project(model, project)
    ]
    if strategy == "coverage":
        return (-len(served_projects), -demand, am.gpu_count, am.uid)
    if strategy == "quality":
        return (-effective_quality(model), -demand, am.gpu_count, am.uid)
    if strategy == "throughput":
        demand_per_work = demand / max(_auto_model_work_size(model), 1.0)
        return (-demand_per_work, -demand, am.gpu_count, am.uid)
    return (-demand, am.gpu_count, am.uid)


def _grow_auto_assignments(state: PlannerState, strategy: str):
    for gp in state.gpus:
        while state.free_gpu_for_pool(gp.uid) > 0:
            candidates = [am for am in state.models if am.gpu_uid == gp.uid]
            candidates.sort(key=lambda am: _auto_assignment_growth_key(state, am, strategy))
            grew = False
            for am in candidates:
                next_count = am.gpu_count + 1
                model = am.model
                spec = resolve_spec_runtime(
                    model, am.spec_method, am.spec_k, state.spec_acceptance, am.prec
                )
                layouts = valid_strategies(
                    model, next_count, gp.gpu, state.mu, state.profiled_non_kv_gb, am.prec, spec
                )
                if not layouts:
                    continue
                layout = _choose_strategy(state, model, gp.gpu, am.prec, layouts, spec)
                if workload_issue(state, model, gp.gpu, am.prec, layout, spec):
                    continue
                am.gpu_count = next_count
                am.tp, am.pp, am.dp = layout
                am.prefill_tp, am.prefill_pp, am.prefill_dp = layout
                grew = True
                break
            if not grew:
                break


def auto_select_models(state: PlannerState, strategy: Optional[str] = None):
    if not state.gpus:
        raise ValueError("Add a GPU pool before auto-selecting models.")

    strategy = normalize_auto_strategy(
        strategy or getattr(state, "auto_strategy", DEFAULT_AUTO_MODEL_STRATEGY)
    )
    state.auto_strategy = strategy
    original_models = list(state.models)
    state.models = []
    projects = [project for project in state.projects if _active_project_demand(project) > 0]
    if not projects:
        projects = [
            Project(
                _next_uid(),
                "Balanced chat",
                0.30,
                1.0,
                1.0,
                min_success_rate=0.90,
                quality_floor=0.55,
            ),
            Project(
                _next_uid(),
                "Coding / reasoning",
                0.55,
                1.0,
                4.0,
                requires=frozenset({"tools", "ctx_128k"}),
                min_success_rate=0.85,
                quality_floor=0.70,
            ),
            Project(
                _next_uid(),
                "Frontier reasoning",
                0.90,
                1.0,
                20.0,
                requires=frozenset({"tools", "reasoning"}),
                min_success_rate=0.95,
                quality_floor=0.90,
            ),
        ]

    selected_keys: set[str] = set()
    ordered_projects = sorted(
        projects,
        key=lambda project: (
            -required_quality(
                project.difficulty,
                project.min_success_rate,
                quality_floor=getattr(project, "quality_floor", 0.0),
            ),
            -_active_project_demand(project),
            -len(project.requires),
        ),
    )

    for project in ordered_projects:
        if strategy in {"coverage", "lean"} and any(
            model_serves_project(am.model, project) for am in state.models
        ):
            continue
        candidates = []
        for model in MODELS.values():
            if (
                model.hidden
                or model.key in selected_keys
                or model.key in state.auto_excluded
                or not model_serves_project(model, project)
            ):
                continue
            placement = plan_model_add(state, model, automatic=True)
            if placement is None:
                continue
            candidates.append(
                (
                    _auto_candidate_key(
                        model,
                        projects if strategy == "coverage" else [project],
                        placement.gpu_count,
                        placement.precision,
                        strategy,
                    ),
                    placement,
                )
            )
        if not candidates:
            continue

        _, selected = min(candidates, key=lambda row: row[0])
        selected.apply(state, auto_selected=True)
        selected_keys.add(selected.model.key)

    if not state.models:
        state.models = original_models
        raise ValueError("No eligible model fits the configured GPU pools and use-case SLOs.")

    if strategy != "lean":
        _seed_empty_auto_pools(state, projects, strategy)
        _grow_auto_assignments(state, strategy)
    state.auto_mode = True
