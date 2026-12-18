"""On-demand comparison of the exact additions available for a model."""

from dataclasses import dataclass

from data import Model, artifact_options
from data.asr_artifacts import NEMO_GUIDE, NEMO_IQ4, nemo_memory_hint
from domain.configuration import PlannerState
from engine.inference.execution import resolve_execution
from engine.placement.addition import has_published_weights, plan_model_add, spark_budget_hint
from engine.placement.formats import auto_configured_model
from presentation.model_picker import placement_label


@dataclass(frozen=True)
class ArtifactChoice:
    artifact_id: str
    label: str
    published: bool
    default: bool
    residency: str
    status: str
    explanation: str
    fits: bool
    source: str
    setup: str
    setup_source: str


def _blocked_reason(state: PlannerState, model: Model, prec: str) -> tuple[str, str]:
    if not state.gpus:
        return "No GPU", "Add a GPU pool to check this option."
    executions = [resolve_execution(pool.gpu, model, prec) for pool in state.gpus]
    if all(execution.status == "unsupported" for execution in executions):
        return "Unsupported", " ".join(dict.fromkeys(execution.note for execution in executions))
    if recipe := model.spark_recipe:
        if hint := spark_budget_hint(state, model, model.selected_artifact_id):
            return f"Needs {hint.percent}% cap", hint.detail
        if not any(
            pool.count >= recipe.tp and execution.status != "unsupported"
            for pool, execution in zip(state.gpus, executions)
        ):
            return f"Needs {recipe.tp} Sparks", "One machine per rank is required."
    return "Doesn't fit", "No compatible layout fits the current memory budget."


def artifact_choices(state: PlannerState, model: Model) -> list[ArtifactChoice]:
    """Only expand the requested model. Never infer feasibility from file size."""
    best = plan_model_add(state, model)
    hint = spark_budget_hint(state, model) if not best else None
    choices = []
    for option in artifact_options(model):
        key = option["key"]
        prec = option["precision"]
        selected = auto_configured_model(model, prec, key)
        profile = selected.quantization_profile(prec)
        published = has_published_weights(selected, prec)
        label = profile.label if profile else option["label"]
        source = ""
        if profile:
            source = profile.source_url or (
                f"https://huggingface.co/{profile.source_repo}/tree/{profile.source_revision}"
            )
        default = best is not None and best.model.selected_artifact_id == key
        plan = best if default else plan_model_add(state, model, artifact_id=key)
        residency = f"{selected.gpu_weight_bytes(prec) / 1e9:.2f} GB device"
        if host := selected.host_weight_bytes(prec):
            residency += f" + {host / 1e9:.2f} GB host"
        if plan:
            _, status, detail = placement_label(
                state,
                plan,
                not (model.is_embedding_model or model.is_decision_model or model.is_asr_model),
            )
            execution = resolve_execution(plan.pool.gpu, selected, prec)
            if plan.fits_now:
                tp, pp, _ = plan.layout
                path = (
                    execution.runtime if execution.runtime != "generic" else execution.path.upper()
                )
                detail = f"{plan.gpu_count} × {plan.pool.gpu.name} · TP{tp} PP{pp} · {path}"
                if execution.status == "estimated":
                    detail += " · runtime estimated"
            else:
                detail = detail or execution.note
        else:
            status, detail = _blocked_reason(state, selected, prec)
        setup = ""
        setup_source = ""
        recipe = selected.spark_recipe or selected.local_recipe
        if recipe and status != "Unsupported":
            setup, setup_source = recipe.description, recipe.source
        elif profile is NEMO_IQ4 and not plan:
            setup = " ".join(
                dict.fromkeys(
                    nemo_memory_hint(pool.gpu.mem / 1e9)
                    for pool in state.gpus
                    if pool.gpu.vendor == "nv"
                )
            )
            setup_source = NEMO_GUIDE
        elif plan and execution.recipe_source:
            setup, setup_source = execution.note, execution.recipe_source
        choices.append(
            ArtifactChoice(
                artifact_id=key,
                label=label,
                published=published,
                default=default,
                residency=residency,
                status=status,
                explanation=detail,
                fits=bool(plan and plan.fits_now),
                source=source,
                setup=setup,
                setup_source=setup_source,
            )
        )
    return sorted(
        choices,
        key=lambda x: (
            not x.default,
            bool(hint and x.artifact_id != hint.model.selected_artifact_id),
            not x.published,
            not x.fits,
            not x.setup,
        ),
    )
