"""View-model rows for the "+ Add model" picker: will it fit, is it good enough?

The picker and manual add share the selected checkpoint, execution settings,
layout and workload probe. The client only filters and sorts these rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from data import PRECISION_LABELS, Model, effective_quality, required_quality
from domain.configuration import PlannerState
from engine.inference.memory import compute_memory
from engine.placement.addition import no_fit_reason, plan_model_add
from engine.placement.eligibility import model_serves_project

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

    @property
    def passes_quality(self) -> bool:
        return self.quality_matches is None or bool(self.quality_matches)

    @property
    def search_text(self) -> str:
        m = self.model
        return f"{m.name} {m.cat} {m.size_label} {m.key} {self.precision_label}".lower()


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


def picker_row(
    state: PlannerState, model: Model, quality_floor: Optional[float], is_llm: bool
) -> PickerRow:
    quality = effective_quality(model) if is_llm else None
    quality_matches = (
        tuple(p.name for p in state.projects if model_serves_project(model, p))
        if is_llm and quality_floor is not None
        else None
    )
    if not state.gpus:
        return PickerRow(
            model,
            PRECISION_LABELS[model.native_precision_key],
            model.gpu_weight_bytes(model.native_precision_key) / 1e9,
            FIT_NO_GPU,
            "add a GPU first",
            "Add a GPU pool to check fit",
            True,
            quality,
            quality_matches,
        )
    plan = plan_model_add(state, model)
    if plan is None:
        precision = model.native_precision_key
        return PickerRow(
            model,
            PRECISION_LABELS[precision],
            model.gpu_weight_bytes(precision) / 1e9,
            FIT_NONE,
            "doesn't fit",
            no_fit_reason(state, model),
            False,
            quality,
            quality_matches,
        )
    gpu = plan.pool.gpu
    configured = plan.model
    precision_label = configured.weight_precision_display(plan.precision)
    if configured.tensorfold:
        precision_label += " · NVMe"
    weights_gb = configured.gpu_weight_bytes(plan.precision) / 1e9
    if plan.issue:
        return PickerRow(
            model,
            precision_label,
            weights_gb,
            FIT_WORKLOAD,
            plan.issue.label,
            plan.issue.detail,
            False,
            quality,
            quality_matches,
        )
    if not plan.fits_now:
        free = state.free_gpu_for_pool(plan.pool.uid)
        return PickerRow(
            model,
            precision_label,
            weights_gb,
            FIT_NEEDS,
            f"needs {plan.gpus_needed} GPU{'' if plan.gpus_needed == 1 else 's'}",
            f"Needs {plan.gpus_needed} × {gpu.name}; {free} free",
            False,
            quality,
            quality_matches,
        )
    tp, pp, _ = plan.layout
    memory = compute_memory(
        configured,
        tp,
        pp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        plan.precision,
        state.decode_efficiency,
    )
    assert memory is not None  # The same configured layout passed the workload probe.
    headroom = memory.kv_reserved
    buffer = "KV" if is_llm else "work buffer"
    cap = gpu.mem * state.mu
    noun = "GPU" if plan.gpu_count == 1 else "GPUs"
    if headroom < TIGHT_KV_HEADROOM_FRACTION * cap:
        left_gb = headroom / 1e9
        if recipe := configured.tensorfold:
            return PickerRow(
                model,
                precision_label,
                weights_gb,
                FIT_TIGHT,
                f"fits on {plan.gpu_count} · tight",
                f"TensorFold TP2 · {memory.weights / 1e9:.1f} GB weights + {left_gb:.1f} GB KV per Spark. "
                f"Engram requires NVMe. Up to {recipe.streams} streams per pair.",
                True,
                quality,
                quality_matches,
            )
        return PickerRow(
            model,
            precision_label,
            weights_gb,
            FIT_TIGHT,
            f"tight · {left_gb:.1f} GB {buffer} left",
            f"Fits on {plan.gpu_count} × {gpu.name}, {left_gb:.1f} GB per GPU left for {buffer}",
            True,
            quality,
            quality_matches,
        )
    return PickerRow(
        model,
        precision_label,
        weights_gb,
        FIT_FITS,
        f"fits on {plan.gpu_count}",
        f"Fits on {plan.gpu_count} free {gpu.name} {noun}",
        True,
        quality,
        quality_matches,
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
