"""Engine placement eligibility."""

from __future__ import annotations

from data import (
    Model,
    model_profile_quality,
    model_profile_success_rate,
)
from data.use_case_modalities import model_workload_kind
from domain.project import Project


def model_serves_project(model: Model, project: Project) -> bool:
    if model_workload_kind(model) != project.workload_kind:
        return False
    if model.decision_profile and not model.decision_profile.supports_request(
        project.task_primitive,
        project.questions_per_request,
        2 if project.task_primitive == "boolean" else project.options_per_question,
    ):
        return False
    if project.workload_kind != "llm":
        if model.is_asr_model:
            if model.realtime_profile is None or (
                not project.batch_eligible and not model.realtime_profile.streaming
            ):
                return False
        else:
            profile = model.decision_profile if model.is_decision_model else model.embedding_profile
            if profile is None:
                return False
            limit = (
                model.embedding_profile.input_limit(
                    query=getattr(project, "kind_key", "") == "search_queries"
                )
                if model.embedding_profile
                else profile.max_sequence_length
            )
            if float(project.scale_kind["token_multiplier"]) > limit:
                return False
        return project.requires <= model.capabilities
    domain = getattr(project, "quality_domain", "general")
    weights = getattr(project, "quality_weights", None)
    return (
        project.requires <= model.capabilities
        and model_profile_quality(model, weights, domain) + 1e-9
        >= float(getattr(project, "quality_floor", 0.0))
        and model_profile_success_rate(model, project.difficulty, weights, domain) + 1e-9
        >= project.min_success_rate
    )


def _active_project_demand(project: Project) -> float:
    return max(0.0, float(project.tokens_day or 0.0)) + 0.25 * max(
        0.0, float(project.latent_jobs_day or 0.0)
    )
