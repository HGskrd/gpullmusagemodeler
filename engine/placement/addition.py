"""Engine placement addition."""

from __future__ import annotations

import math
from dataclasses import dataclass

from data import (
    PRECISIONS,
    Model,
    artifact_options,
    default_artifact_id,
)
from data.artifacts import artifact_profiles
from data.deepseek_spark import SPARK_RECIPES
from domain.assignments import GpuPool
from domain.configuration import PlannerState
from domain.hardware import add_model_assignment
from engine.inference.execution import resolve_execution
from engine.inference.memory import (
    per_gpu_weight_budget,
    resident_weights_per_gpu,
    spark_fits,
    spark_required_bytes,
)
from engine.inference.parallelism import tp_supported
from engine.inference.strategies import valid_strategies
from engine.placement.feasibility import FitIssue, Layout, workload_issue
from engine.placement.formats import _replica_counts, auto_configured_model
from engine.placement.hosts import host_overflow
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


def has_published_weights(model: Model, prec: str) -> bool:
    """Checkpoint evidence only. Execution and traffic have independent evidence."""
    profile = model.quantization_profile(prec)
    return profile is not None and profile.source_kind == "exact"


def _automatic_formats(model: Model) -> list[tuple[str, Model]]:
    """Include alternate released checkpoints sharing a precision slot."""
    formats = [(prec, auto_configured_model(model, prec)) for prec in PRECISIONS]
    defaults = {m.selected_artifact_id for _, m in formats}
    for profile in artifact_profiles(model.key):
        if profile.artifact_id not in defaults:
            prec = profile.precision_key
            formats.append((prec, auto_configured_model(model, prec, profile.artifact_id)))
    return formats


def _candidate_formats(model: Model, artifact_id: str) -> list[tuple[str, Model]]:
    if not artifact_id:
        return _automatic_formats(model)
    # Validate against fresh choices. Historical pins are for saved scenarios only.
    for option in artifact_options(model):
        if option["key"] == artifact_id:
            prec = option["precision"]
            return [(prec, auto_configured_model(model, prec, artifact_id))]
    raise ValueError("Select an available artifact for this model.")


@dataclass(frozen=True)
class SparkBudgetHint:
    model: Model
    percent: int
    detail: str


def spark_budget_hint(
    state: PlannerState, model: Model, artifact_id: str = ""
) -> SparkBudgetHint | None:
    """Find a reachable slider setting for a blocked recipe, without changing the scenario."""
    hints = []
    for (key, pin), recipe in SPARK_RECIPES.items():
        if key != model.key or (artifact_id and pin != artifact_id):
            continue
        configured = auto_configured_model(model, recipe.profile.precision_key, pin)
        for pool in state.gpus:
            gpu = pool.gpu
            if (
                pool.count < recipe.tp
                or resolve_execution(gpu, configured, recipe.profile.precision_key).status
                == "unsupported"
            ):
                continue
            runtime = state.profiled_non_kv_gb
            required = spark_required_bytes(recipe, runtime)
            cap = math.ceil(100 * max(recipe.min_utilization, required / gpu.mem))
            if cap > 98 or state.mu >= cap / 100 or not spark_fits(recipe, gpu, cap / 100, runtime):
                continue
            hints.append(
                SparkBudgetHint(
                    configured,
                    cap,
                    f"{recipe.profile.label} needs at least {cap}% gpu_mem_util "
                    f"({required / 1e9:.2f} GB per Spark including runtime and reserved cache). "
                    "Check free memory and the launch requirements before changing the cap.",
                )
            )
    return min(hints, key=lambda hint: hint.percent, default=None)


def no_fit_reason(state: PlannerState, model: Model, artifact_id: str = "") -> str:
    subject = f"The selected artifact for {model.name}" if artifact_id else model.name
    reason = f"{subject} does not fit on any configured GPU pool under the current settings."
    if hint := spark_budget_hint(state, model, artifact_id):
        return f"{reason} {hint.detail}"
    if len(state.gpus) != 1 or state.gpus[0].count != 1:
        return reason
    gpu = state.gpus[0].gpu
    supported = []
    unsupported = []
    for prec, configured in _candidate_formats(model, artifact_id):
        label = configured.weight_precision_display(prec)
        if not has_published_weights(configured, prec):
            label += " estimate"
        if resolve_execution(gpu, configured, prec).status == "unsupported" or not tp_supported(
            configured, 1
        ):
            unsupported.append(label)
        else:
            device = resident_weights_per_gpu(configured, 1, 1, prec)
            host = configured.host_weight_bytes(prec) if gpu.unified_memory else 0
            supported.append((device + host, label, host))
    if supported:
        size, label, host = min(supported)
        budget = per_gpu_weight_budget(gpu, state.mu, state.profiled_non_kv_gb)
        if host:
            physical = (gpu.system_memory_gb or gpu.mem_gb) * 1e9
            shared = max(0.0, physical * state.mu - state.profiled_non_kv_gb * 1e9)
            reason += (
                f" Smallest supported weights ({label}) need {size / 1e9:.1f} GB including "
                f"{host / 1e9:.1f} GB of host tables. After runtime, {shared / 1e9:.1f} GB "
                f"of unified memory is available, with a {budget / 1e9:.1f} GB GPU limit."
            )
        else:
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
    artifact_id: str = "",
) -> ModelAddPlan | None:
    """Find a usable layout before ranking placements by the existing policy.

    Manual selection prefers the released precision on free GPUs. Automatic
    selection minimizes the GPU count and never stages an idle model. At equal
    count prefer a published artifact to an assumed conversion. An explicit
    choice can change the layout, but must never substitute a different build.
    """
    if automatic and model.local_capacity_proxy:
        return None
    formats = _candidate_formats(model, artifact_id)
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
            published = has_published_weights(configured, prec)
            native = not automatic and published and prec == model.native_precision_key
            for count in _replica_counts(
                configured, gpu, state.mu, state.profiled_non_kv_gb, maximum
            ):
                available = count <= free
                rank = (
                    not available,
                    not (native and available),
                    count,
                    not published,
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
                if available and configured.conditional_memory_on_host:
                    candidates = [
                        layout
                        for layout in candidates
                        if not host_overflow(state, gp, configured, prec, layout)
                    ]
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
