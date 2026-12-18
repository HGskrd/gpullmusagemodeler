"""View-model rows for the "+ Add model" picker: will it fit, is it good enough?

The picker and manual add share the selected checkpoint, execution settings,
layout and workload probe. The client only filters and sorts these rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from data import Model, effective_quality, required_quality
from data.asr_artifacts import NEMO_IQ4, NEMO_OFFLOAD, TRANSCRIBE
from data.local_deployments import ConditionalSetup, setup_references
from domain.configuration import PlannerState
from engine.inference.execution import resolve_execution
from engine.inference.memory import compute_memory
from engine.placement.addition import (
    ModelAddPlan,
    has_published_weights,
    no_fit_reason,
    plan_model_add,
    spark_budget_hint,
)
from engine.placement.eligibility import model_serves_project
from engine.placement.formats import auto_configured_model

# A placement that fits is flagged "tight" when the per-GPU memory left for KV
# cache (gpu mem x mu - weights - profiled non-KV) is below this share of the
# per-GPU memory cap (gpu mem x mu). Below ~15 % the replica can hold only a
# few long-context sequences, so concurrency is likely to be KV-bound.
TIGHT_KV_HEADROOM_FRACTION = 0.15

FIT_FITS = "fits"
FIT_TIGHT = "tight"
FIT_NEEDS = "needs"
FIT_WORKLOAD = "workload"
FIT_NONE = "none"
FIT_NO_GPU = "nogpu"


@dataclass(frozen=True)
class PickerRow:
    model: Model
    precision_label: str
    weights_gb: Optional[float]
    fit: str
    fit_label: str
    fit_title: str
    passes_fit: bool
    quality: Optional[float]
    # None means the filter is inactive. An empty tuple means no match.
    quality_matches: tuple[str, ...] | None
    published: bool
    artifact_id: str
    conditions: str

    @property
    def passes_quality(self) -> bool:
        return self.quality_matches is None or bool(self.quality_matches)

    @property
    def search_text(self) -> str:
        m = self.model
        return (
            f"{m.name} {m.cat} {m.size_label} {m.key} {self.precision_label} "
            f"{self.artifact_id.split('@')[0]} {self.conditions}"
        ).lower()


def panel_quality_floor(state: PlannerState) -> Optional[float]:
    """Lowest LLM threshold for display. Each use case has its own profile."""
    return min(
        (
            required_quality(p.difficulty, p.min_success_rate, quality_floor=p.quality_floor)
            for p in state.projects
            if p.workload_kind == "llm"
        ),
        default=None,
    )


def reference_setups(state: PlannerState, model: Model) -> tuple[ConditionalSetup, ...]:
    return tuple(
        dict.fromkeys(
            setup
            for pool in state.gpus
            for setup in setup_references(model.key, pool.gpu, pool.count)
        )
    )


def picker_row(
    state: PlannerState, model: Model, quality_floor: Optional[float], is_llm: bool
) -> PickerRow:
    plan = plan_model_add(state, model) if state.gpus else None
    hint = spark_budget_hint(state, model) if not plan else None
    configured = plan.model if plan else hint.model if hint else model
    precision = plan.precision if plan else model.native_precision_key
    if hint and (recipe := configured.spark_recipe):
        precision = recipe.profile.precision_key
    nemo_devices = [
        p.gpu.mem / 1e9 for p in state.gpus if model.key == TRANSCRIBE and p.gpu.vendor == "nv"
    ]
    if not plan and any(gb in NEMO_OFFLOAD or gb == 24 for gb in nemo_devices):
        precision = NEMO_IQ4.precision_key
        configured = auto_configured_model(model, precision, NEMO_IQ4.artifact_id)
    quality = effective_quality(configured) if is_llm else None
    quality_matches = (
        tuple(p.name for p in state.projects if model_serves_project(configured, p))
        if is_llm and quality_floor is not None
        else None
    )
    published = has_published_weights(configured, precision)
    profile = configured.quantization_profile(precision)
    conditions = []
    if not published:
        conditions.append(
            "Hypothetical local estimate" if model.local_capacity_proxy else "Estimated conversion"
        )
    if plan:
        execution = resolve_execution(plan.pool.gpu, configured, precision)
        if execution.path == "w4a16":
            conditions.append("W4A16")
    if recipe := configured.spark_recipe:
        conditions.append(f"{recipe.runtime} TP{recipe.tp}")
        if recipe.nvme_engram:
            conditions.append("Headless + NVMe" if recipe.tp == 1 else "NVMe")
    if host := configured.host_weight_bytes(precision):
        conditions.append(f"{host / 1e9:.1f} GB host")
    if configured.realtime_profile and configured.realtime_profile.tokenizer_resident_bytes:
        conditions.append("Includes audio tokenizer")
    if model.key == "cohere-transcribe-03-2026":
        conditions.append("Gated config · estimated architecture")
    setups = reference_setups(state, model)
    if setups:
        conditions.append(f"{setups[0].kind} setup in Weights")
    if profile is NEMO_IQ4 and not plan:
        conditions.append(
            "CPU offload in Weights"
            if all(gb in NEMO_OFFLOAD for gb in nemo_devices)
            else "24 GB setup in Weights"
        )
    if not state.gpus:
        fit, label, title = FIT_NO_GPU, "add a GPU first", "Add a GPU pool to check fit"
    elif hint:
        fit, label, title = FIT_NONE, f"needs {hint.percent}% cap", hint.detail
    elif not plan and setups:
        fit, label, title = FIT_NONE, f"{setups[0].kind} setup only", setups[0].description
    elif plan is None:
        fit, label, title = FIT_NONE, "doesn't fit", no_fit_reason(state, model)
    else:
        fit, label, title = placement_label(state, plan, is_llm)
        if not published:
            title += " Capacity estimate only. A compatible conversion and runtime are required."
            if fit == FIT_FITS:
                label = f"estimate · {plan.gpu_count} GPU{'' if plan.gpu_count == 1 else 's'}"
    return PickerRow(
        model=model,
        precision_label=configured.weight_precision_display(precision),
        weights_gb=configured.gpu_weight_bytes(precision) / 1e9,
        fit=fit,
        fit_label=label,
        fit_title=title,
        passes_fit=fit in {FIT_NO_GPU, FIT_FITS, FIT_TIGHT},
        quality=quality,
        quality_matches=quality_matches,
        published=published,
        artifact_id=configured.selected_artifact_id or (profile.artifact_id if profile else ""),
        conditions=" · ".join(conditions),
    )


def placement_label(state: PlannerState, plan: ModelAddPlan, is_llm: bool) -> tuple[str, str, str]:
    """The quick-add row and the individual artifact preview use one fit vocabulary."""
    if plan.issue:
        return FIT_WORKLOAD, plan.issue.label, plan.issue.detail
    gpu = plan.pool.gpu
    if not plan.fits_now:
        free = state.free_gpu_for_pool(plan.pool.uid)
        return (
            FIT_NEEDS,
            f"needs {plan.gpus_needed} GPU{'' if plan.gpus_needed == 1 else 's'}",
            f"Needs {plan.gpus_needed} × {gpu.name}, {free} free",
        )
    tp, pp, dp = plan.layout
    memory = compute_memory(
        plan.model,
        tp,
        pp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        plan.precision,
        state.decode_efficiency,
        dp=dp,
    )
    assert memory is not None  # The same configured layout passed the workload probe.
    headroom = memory.kv_reserved
    buffer = "KV" if is_llm else "work buffer"
    noun = "GPU" if plan.gpu_count == 1 else "GPUs"
    tight = headroom < TIGHT_KV_HEADROOM_FRACTION * gpu.mem * state.mu
    if recipe := plan.model.spark_recipe:
        return (
            FIT_TIGHT if tight else FIT_FITS,
            f"fits on {plan.gpu_count}" + (" · tight" if tight else ""),
            recipe.description,
        )
    if tight:
        return (
            FIT_TIGHT,
            f"tight · {headroom / 1e9:.1f} GB {buffer} left",
            f"Fits on {plan.gpu_count} × {gpu.name}, {headroom / 1e9:.1f} GB per GPU left for {buffer}",
        )
    return (
        FIT_FITS,
        f"fits on {plan.gpu_count}",
        f"Fits on {plan.gpu_count} free {gpu.name} {noun}",
    )


def picker_rows(
    state: PlannerState, groups: dict[str, list[Model]], kind: Optional[str]
) -> dict[str, list[PickerRow]]:
    """Rows for one picker kind, keeping catalog grouping and order.

    Quality (and the quality-floor chip) applies to LLMs only.
    """
    is_llm = kind == "llm"
    floor = panel_quality_floor(state) if is_llm else None
    return {
        cat: [picker_row(state, m, floor, is_llm) for m in models] for cat, models in groups.items()
    }
