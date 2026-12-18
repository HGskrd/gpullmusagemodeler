"""Engine placement addition."""

from __future__ import annotations

from dataclasses import dataclass

from data import (
    PRECISIONS,
    Model,
    default_artifact_id,
)
from data.artifacts import artifact_profiles
from domain.assignments import GpuPool
from domain.configuration import PlannerState
from domain.hardware import add_model_assignment
from engine.inference.execution import resolve_execution
from engine.inference.memory import per_gpu_weight_budget, resident_weights_per_gpu
from engine.inference.strategies import valid_strategies
from engine.placement.feasibility import FitIssue, Layout, workload_issue
from engine.placement.formats import _replica_counts, auto_configured_model
from engine.placement.strategies import _choose_strategy


@dataclass(frozen=True)
class ModelAddPlan:
    """The exact checkpoint, placement and settings to commit on selection.

    A row that needs occupied GPUs can be staged at zero allocation. A row
    blocked by the workload can still be inspected and the workload edited.
    Neither counts as a fit or is eligible for automatic selection.
    """

    pool: GpuPool
    model: Model
    precision: str
    gpu_count: int
    gpus_needed: int
    layout: Layout
    issue: FitIssue | None = None

    @property
    def fits_now(self) -> bool:
        return self.gpu_count > 0 and self.issue is None

    def apply(self, state: PlannerState, *, auto_selected: bool = False) -> None:
        add_model_assignment(
            state,
            self.model.key,
            self.pool.uid,
            self.gpu_count,
            self.precision,
            configuration=self.model,
            layout=self.layout,
            auto_selected=auto_selected,
        )


def _automatic_formats(model: Model) -> list[tuple[str, Model]]:
    """Include alternate released checkpoints sharing a precision slot."""
    formats = [(prec, auto_configured_model(model, prec)) for prec in PRECISIONS]
    defaults = {m.selected_artifact_id for _, m in formats}
    for profile in artifact_profiles(model.key):
        if profile.artifact_id not in defaults:
            prec = profile.precision_key
            formats.append((prec, auto_configured_model(model, prec, profile.artifact_id)))
    return formats


def no_fit_reason(state: PlannerState, model: Model) -> str:
    reason = f"{model.name} does not fit on any configured GPU pool under the current memory cap."
    if len(state.gpus) != 1 or state.gpus[0].count != 1:
        return reason
    gpu = state.gpus[0].gpu
    supported = []
    unsupported = []
    for prec, configured in _automatic_formats(model):
        label = configured.weight_precision_display(prec)
        if resolve_execution(gpu, configured, prec).status == "unsupported":
            unsupported.append(label)
        else:
            supported.append((resident_weights_per_gpu(configured, 1, 1, prec), label))
    if supported:
        size, label = min(supported)
        budget = per_gpu_weight_budget(gpu, state.mu, state.profiled_non_kv_gb)
        reason += f" Smallest supported weights ({label}) need {size / 1e9:.1f} GB. {budget / 1e9:.1f} GB available after runtime."
    if unsupported:
        reason += f" Unsupported on {gpu.name}: {', '.join(dict.fromkeys(unsupported))}."
    return reason


def plan_model_add(
    state: PlannerState,
    model: Model,
    *,
    automatic: bool = False,
    pool: GpuPool | None = None,
) -> ModelAddPlan | None:
    """Find a usable layout before ranking placements by the existing policy.

    Manual selection prefers the released precision on free GPUs. Automatic
    selection minimizes the GPU count and never stages an idle model.
    """
    if automatic and model.local_capacity_proxy:
        return None
    formats = _automatic_formats(model)
    best: ModelAddPlan | None = None
    best_rank: tuple | None = None
    for gp in [pool] if pool else state.gpus:
        gpu = gp.gpu
        free = state.free_gpu_for_pool(gp.uid)
        maximum = free if automatic else gp.count
        if maximum < 1:
            continue
        for prec, configured in formats:
            if resolve_execution(gpu, configured, prec).status == "unsupported":
                continue
            native = not automatic and prec == model.native_precision_key
            for count in _replica_counts(
                configured, gpu, state.mu, state.profiled_non_kv_gb, maximum
            ):
                available = count <= free
                rank = (
                    not available,
                    not (native and available),
                    count,
                    PRECISIONS.index(prec),
                    configured.selected_artifact_id != default_artifact_id(model, prec),
                    -gpu.mem if automatic else 0,
                    -free,
                    gp.uid if automatic else -gp.count,
                )
                # Later counts cannot outrank an already usable placement.
                if best_rank is not None and (False, *rank) >= best_rank:
                    break
                candidates = valid_strategies(
                    configured, count, gpu, state.mu, state.profiled_non_kv_gb, prec
                )
                if not candidates:
                    continue
                layout = _choose_strategy(state, configured, gpu, prec, candidates)
                issue = workload_issue(state, configured, gpu, prec, layout)
                candidate_rank = (issue is not None, *rank)
                if (not automatic or issue is None) and (
                    best_rank is None or candidate_rank < best_rank
                ):
                    best_rank = candidate_rank
                    best = ModelAddPlan(
                        gp,
                        configured,
                        prec,
                        count if available else 0,
                        count,
                        layout if available else (1, 1, 1),
                        issue,
                    )
                # A context cap is independent of topology and memory size.
                if issue is None or issue.context_limited:
                    break
    return best
