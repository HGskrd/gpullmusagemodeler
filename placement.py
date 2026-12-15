"""Placement, retune, and auto-select engines for the GPU/LLM Usage Modeler."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

from calc import (
    PrefillResult,
    SpecRuntime,
    avg_dist,
    compute_decision,
    compute_decode,
    compute_embedding_distribution,
    compute_memory,
    compute_prefill,
    compute_realtime_capacity,
    context_supported,
    default_strategy,
    effective_prefill_length,
    per_gpu_weight_budget,
    resident_weights_per_gpu,
    resolve_execution,
    resolve_spec_runtime,
    spec_runtime_for,
    tp_supported,
    valid_strategies,
)
from data import (
    EMBEDDING_DOC_BUCKETS,
    GPU,
    INPUT_BUCKETS,
    MODELS,
    OUTPUT_BUCKETS,
    PRECISIONS,
    Model,
    configured_model,
    default_artifact_id,
    effective_quality,
    model_profile_quality,
    model_profile_success_rate,
    required_quality,
)
from data.artifacts import artifact_profiles
from data.task_primitives import supports_task
from data.use_case_modalities import model_workload_kind
from deployment import Deployment, ResolvedAssignment
from state import (
    DEFAULT_AUTO_MODEL_STRATEGY,
    GpuPool,
    ModelAssignment,
    PlannerState,
    Project,
    _next_uid,
    add_model_assignment,
    change_gpu_qty,
    normalize_auto_strategy,
    set_model_gpu_count,
)


def auto_configured_model(model: Model, precision: str, artifact_id: str = "") -> Model:
    """Return the Model view a newly added 'auto' assignment evaluates at ``precision``."""
    artifact_id = artifact_id or default_artifact_id(model, precision)
    if MODELS.get(model.key) is model:
        return configured_model(model.key, artifact_id, "auto", "auto", "auto")
    return replace(
        model,
        selected_artifact_id=artifact_id,
        execution_backend="auto",
        cache_precision="auto",
        recurrent_precision="auto",
    )


def _replica_counts(model: Model, gpu: GPU, mu: float, runtime_gb: float, maximum: int):
    """Only search sizes that could hold one replica.

    More data-parallel replicas cannot help the first request fit. A pool
    may have 100,000 GPUs, but one replica is limited by heads and layers.
    """
    if maximum < 1 or per_gpu_weight_budget(gpu, mu, runtime_gb) <= 0:
        return
    yield 1
    if maximum == 1:
        return
    yield from sorted(
        {
            tp * pp
            for tp in range(1, min(maximum, model.num_heads) + 1)
            if tp_supported(model, tp) and per_gpu_weight_budget(gpu, mu, runtime_gb, tp) > 0
            for pp in range(1, min(maximum // tp, model.layers) + 1)
            if tp * pp > 1
        }
    )


def _min_gpu_count_for_pool(
    m: Model,
    g: GPU,
    mu: float,
    profiled_non_kv_gb: float,
    prec: str,
    max_gpu_count: int,
    spec: SpecRuntime | None = None,
) -> float:
    if resolve_execution(g, m, prec).status == "unsupported":
        return math.inf
    for gpu_count in _replica_counts(m, g, mu, profiled_non_kv_gb, max_gpu_count):
        if valid_strategies(m, gpu_count, g, mu, profiled_non_kv_gb, prec, spec):
            return gpu_count
    return math.inf


def _best_precision_need(needs: dict[str, float]) -> tuple[Optional[str], float]:
    finite = [(prec, need) for prec, need in needs.items() if not math.isinf(need)]
    if not finite:
        return None, math.inf
    return min(finite, key=lambda item: (item[1], PRECISIONS.index(item[0])))


def _gpu_count_options(max_avail: int, current_count: int, gpu: Optional[GPU]) -> list[int]:
    max_count = max(0, int(max_avail or 0))
    current = min(max(0, int(current_count or 0)), max_count)
    options = {0, current, max_count}

    options.update(range(1, min(max_count, 8) + 1))
    options.update(range(10, min(max_count, 16) + 1, 2))

    for count in (24, 32, 48, 64, 96, 128, 192, 256):
        if count <= max_count:
            options.add(count)

    if gpu is not None:
        node_size = max(int(getattr(gpu, "node_size", 1) or 1), 1)
        for count in range(node_size, max_count + 1, node_size):
            options.add(count)

    return sorted(count for count in options if 0 <= count <= max_count)


def _probe_batch_sizes(dp: int) -> list[int]:
    values = {max(1, dp)}
    while max(values) < 128:
        values.add(max(values) * 2)
    return sorted(values)


Layout = tuple[int, int, int]


@dataclass(frozen=True)
class FitIssue:
    label: str
    detail: str
    context_limited: bool = False


def prefill_probe(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    layout: Layout,
    spec: SpecRuntime | None,
    batch: int = 1,
) -> PrefillResult | None:
    """A cache hit skips prompt work but the whole prompt must remain resident."""
    tp, pp, dp = layout
    prompt = avg_dist(state.in_dist, INPUT_BUCKETS)
    return compute_prefill(
        model,
        tp,
        pp,
        batch,
        dp,
        effective_prefill_length(prompt, state.prefix_hit_rate),
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        prec,
        state.prefill_efficiency,
        spec,
        kv_residency_seq_len=prompt,
    )


def _sample_performance(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    layout: Layout,
    batch: int,
    spec: SpecRuntime | None,
    phase: str,
) -> tuple[float, float] | None:
    """Probe the same workload as the model's chart, in its own units."""
    tp, pp, dp = layout
    if model.is_decision_model:
        decision = compute_decision(
            model,
            layout,
            batch,
            state.task_il,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.prefill_efficiency,
        )
        return (decision.input_tps, decision.rps) if decision else None
    if model.is_embedding_model:
        embedding = compute_embedding_distribution(
            model,
            layout,
            batch,
            state.embedding_doc_dist,
            EMBEDDING_DOC_BUCKETS,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.prefill_efficiency,
        )
        return (embedding.tps, embedding.rps) if embedding else None
    if model.is_asr_model:
        speech = compute_realtime_capacity(
            model,
            layout,
            batch,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.decode_efficiency,
        )
        if speech is None or speech.realtime_factor < 1:
            return None
        return (speech.total_tps, speech.realtime_factor)
    if phase == "prefill":
        prefill = prefill_probe(state, model, gpu, prec, layout, spec, batch)
        return (prefill.tps, prefill.rps) if prefill else None
    decode = compute_decode(
        model,
        tp,
        pp,
        batch,
        dp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        prec,
        state.in_dist,
        state.out_dist,
        state.decode_efficiency,
        spec,
    )
    return (decode.tps, -decode.lat) if decode else None


def workload_issue(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    layout: Layout,
    spec: SpecRuntime | None = None,
) -> FitIssue | None:
    """Explain a resident layout with no capacity at the current workload."""
    if _sample_performance(state, model, gpu, prec, layout, 1, spec, "decode") is not None:
        if model_workload_kind(model) == "llm":
            prefill = prefill_probe(state, model, gpu, prec, layout, spec)
            if prefill is None or prefill.max_batch < 1:
                return FitIssue(
                    "prefill limit",
                    "Weights fit, but the full prompt and prefill workspace exceed the available memory. Shorten the prompt or free more memory.",
                )
        return None
    if model.decision_profile:
        length = state.task_il
        limit = model.decision_profile.max_sequence_length
    elif model.embedding_profile:
        length = max(
            (b.length for b, w in zip(EMBEDDING_DOC_BUCKETS, state.embedding_doc_dist) if w > 0),
            default=0,
        )
        limit = model.embedding_profile.max_sequence_length
        if not model.embedding_profile.contextual_chunk_tokens:
            length = min(length, limit)
    elif model.realtime_profile:
        return FitIssue(
            "no streams",
            "The selected layout cannot sustain one audio stream. Check the work buffer and stream rate.",
        )
    else:
        length = avg_dist(state.in_dist, INPUT_BUCKETS) + avg_dist(state.out_dist, OUTPUT_BUCKETS)
        limit = model.max_context_tokens
        if context_supported(model, length):
            return FitIssue(
                "no KV slots",
                "Weights fit, but the KV cache cannot hold one average request. Shorten the workload or free more memory.",
            )
    if length > limit:
        return FitIssue(
            "context limit",
            f"The current workload needs {length:,} tokens. This model allows {limit:,}. Shorten the input or output.",
            context_limited=True,
        )
    return FitIssue(
        "work buffer",
        "Weights fit, but the work buffer cannot hold one request at the selected input length.",
    )


def _choose_strategy(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    candidates: list[Layout],
    spec: SpecRuntime | None = None,
    phase: str = "decode",
) -> Layout:
    if len(candidates) == 1:
        return candidates[0]

    def score(layout: Layout) -> tuple:
        tp, pp, dp = layout
        peak = max(
            (
                metric
                for bs in _probe_batch_sizes(dp)
                if (metric := _sample_performance(state, model, gpu, prec, layout, bs, spec, phase))
                is not None
            ),
            default=None,
        )
        mem = compute_memory(
            model,
            tp,
            pp,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.prefill_efficiency if phase == "prefill" else state.decode_efficiency,
            spec,
        )
        return (
            workload_issue(state, model, gpu, prec, layout, spec) is None,
            peak is not None,
            peak,
            tp <= gpu.node_size,
            min(tp, gpu.node_size),
            dp,
            -pp,
            mem.kv_budget if mem else 0.0,
        )

    return max(candidates, key=score)


def _preferred_strategy(state: PlannerState, am: ModelAssignment, gpu: GPU, phase: str) -> Layout:
    model = am.model
    spec = resolve_spec_runtime(model, am.spec_method, am.spec_k, state.spec_acceptance, am.prec)
    candidates = valid_strategies(
        model, am.gpu_count, gpu, state.mu, state.profiled_non_kv_gb, am.prec, spec
    )
    if not candidates:
        return default_strategy(
            model, am.gpu_count, gpu, state.mu, state.profiled_non_kv_gb, am.prec, spec
        )
    return _choose_strategy(state, model, gpu, am.prec, candidates, spec, phase)


def _retune_model(state: PlannerState, am: ModelAssignment, preserve_existing: bool = False):
    if am.gpu_count <= 0:
        am.tp = 1
        am.pp = 1
        am.dp = 1
        am.prefill_tp = 1
        am.prefill_pp = 1
        am.prefill_dp = 1
        return

    gp = state.find_gpu(am.gpu_uid)
    if gp is None:
        return

    model = am.model
    spec = resolve_spec_runtime(model, am.spec_method, am.spec_k, state.spec_acceptance, am.prec)
    if model.is_decision_model or getattr(model, "embedding_profile", None) is not None:
        embedding_default = _preferred_strategy(state, am, gp.gpu, "prefill")
        if not preserve_existing:
            am.tp, am.pp, am.dp = embedding_default
            am.prefill_tp, am.prefill_pp, am.prefill_dp = embedding_default
            return

        valid = valid_strategies(
            model,
            am.gpu_count,
            gp.gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            spec,
        )
        if (am.prefill_tp, am.prefill_pp, am.prefill_dp) not in valid:
            am.prefill_tp, am.prefill_pp, am.prefill_dp = embedding_default
        am.tp, am.pp, am.dp = am.prefill_tp, am.prefill_pp, am.prefill_dp
        return

    decode_default = _preferred_strategy(state, am, gp.gpu, "decode")
    # A ModelAssignment has one physical GPU allocation. Until separate prefill and
    # decode pools are represented explicitly, both phases must share one resident
    # TP/PP/DP layout or the planner would double-count the same GPUs and VRAM.
    prefill_default = decode_default
    if not preserve_existing:
        am.tp, am.pp, am.dp = decode_default
        am.prefill_tp, am.prefill_pp, am.prefill_dp = prefill_default
        return

    decode_valid = valid_strategies(
        model,
        am.gpu_count,
        gp.gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        spec,
    )
    if (am.tp, am.pp, am.dp) not in decode_valid:
        am.tp, am.pp, am.dp = decode_default

    # Prefill shares the decode layout (see above), so one validity set covers both.
    if (am.prefill_tp, am.prefill_pp, am.prefill_dp) not in decode_valid or (
        am.prefill_tp,
        am.prefill_pp,
        am.prefill_dp,
    ) != (am.tp, am.pp, am.dp):
        am.prefill_tp, am.prefill_pp, am.prefill_dp = am.tp, am.pp, am.dp


def retune_models(state: PlannerState, preserve_existing: bool = True):
    before = [
        (am.uid, am.gpu_count, am.tp, am.pp, am.dp, am.prefill_tp, am.prefill_pp, am.prefill_dp)
        for am in state.models
    ]
    for am in state.models:
        if am.gpu_count > 0:
            _retune_model(state, am, preserve_existing=preserve_existing)
    after = [
        (am.uid, am.gpu_count, am.tp, am.pp, am.dp, am.prefill_tp, am.prefill_pp, am.prefill_dp)
        for am in state.models
    ]
    if after != before:
        state.touch()


def _assignment_memories(state: PlannerState, am: ModelAssignment, gpu: GPU):
    if am.tp * am.pp * am.dp != am.gpu_count or (am.prefill_tp, am.prefill_pp, am.prefill_dp) != (
        am.tp,
        am.pp,
        am.dp,
    ):
        return None, None
    model = am.model
    spec = spec_runtime_for(state, am, model)
    prefill_mem = compute_memory(
        model,
        am.prefill_tp,
        am.prefill_pp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        state.prefill_efficiency,
        spec,
    )
    decode_mem = compute_memory(
        model,
        am.tp,
        am.pp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        state.decode_efficiency,
        spec,
    )
    return prefill_mem, decode_mem


def assignment_issue(state: PlannerState, am: ModelAssignment) -> FitIssue | None:
    """Report the first blocking condition for the selected deployment."""
    pool = state.find_gpu(am.gpu_uid)
    if not pool or am.gpu_count <= 0:
        return FitIssue("not deployed", "Assign free GPUs to this model to see capacity.")
    gpu = pool.gpu
    model = am.model
    execution = resolve_execution(gpu, model, am.prec)
    if execution.status == "unsupported":
        return FitIssue("unsupported", execution.note)
    if (
        am.tp * am.pp * am.dp != am.gpu_count
        or (am.tp, am.pp, am.dp) != (am.prefill_tp, am.prefill_pp, am.prefill_dp)
        or not tp_supported(model, am.tp)
        or not 1 <= am.pp <= model.layers
    ):
        return FitIssue(
            "no layout",
            "No compatible shared prefill and decode layout fits this allocation. Change the GPU count or weights.",
        )
    spec = spec_runtime_for(state, am, model)
    if (
        compute_memory(
            model,
            am.tp,
            am.pp,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.decode_efficiency,
            spec,
        )
        is None
    ):
        return FitIssue(
            "doesn't fit",
            "Resident weights and runtime memory exceed the per-GPU budget. Change the weights, GPU count or memory cap.",
        )
    return workload_issue(state, model, gpu, am.prec, (am.tp, am.pp, am.dp), spec)


def get_deployed(state: PlannerState, phase: str = "decode") -> list[ResolvedAssignment]:
    return list(resolve_deployment(state).for_phase(phase))


def resolve_deployment(state: PlannerState) -> Deployment:
    prefill = []
    decode = []
    for am in state.models:
        if am.gpu_count <= 0:
            continue
        gp = state.find_gpu(am.gpu_uid)
        if gp is None:
            continue
        prefill_mem, decode_mem = _assignment_memories(state, am, gp.gpu)
        if prefill_mem is not None:
            prefill.append(ResolvedAssignment(am, gp.gpu, "prefill", prefill_mem, decode_mem))
        if decode_mem is not None:
            decode.append(ResolvedAssignment(am, gp.gpu, "decode", prefill_mem, decode_mem))
    return Deployment(prefill=tuple(prefill), decode=tuple(decode))


def _model_serves_project(model: Model, project: Project) -> bool:
    if model_workload_kind(model) != project.workload_kind:
        return False
    if project.workload_kind == "decision" and not supports_task(model, project.task_primitive):
        return False
    if project.workload_kind != "llm":
        if model.is_asr_model:
            if model.realtime_profile is None or (
                not project.batch_eligible and not model.realtime_profile.streaming
            ):
                return False
        else:
            profile = model.decision_profile if model.is_decision_model else model.embedding_profile
            if (
                profile is None
                or float(project.scale_kind["token_multiplier"]) > profile.max_sequence_length
            ):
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


def _auto_assignment_demand(state: PlannerState, am: ModelAssignment) -> float:
    model = am.model
    demand = sum(
        _active_project_demand(project)
        for project in state.projects
        if _model_serves_project(model, project)
    )
    return demand or model.quality * 1e6


def _auto_model_value(model: Model, projects: list[Project]) -> float:
    value = 0.0
    for project in projects:
        if not _model_serves_project(model, project):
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
    return [project for project in projects if _model_serves_project(model, project)]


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
        project for project in state.projects if _model_serves_project(model, project)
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
            _model_serves_project(am.model, project) for am in state.models
        ):
            continue
        candidates = []
        for model in MODELS.values():
            if (
                model.hidden
                or model.key in selected_keys
                or model.key in state.auto_excluded
                or not _model_serves_project(model, project)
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


def apply_gpu_expansion(state: PlannerState, model_uid: int, added_gpus: int = 1) -> None:
    """Grow and retune one assignment using the pool's purchase constraints."""
    assignment = state.find_model(model_uid)
    if assignment is None:
        raise ValueError("Model assignment not found.")
    added_gpus = max(1, int(added_gpus))
    target = assignment.gpu_count + added_gpus
    for changed in change_gpu_qty(state, assignment.gpu_uid, added_gpus):
        _retune_model(state, changed)
    changed = set_model_gpu_count(state, model_uid, target)
    if changed is not None:
        _retune_model(state, changed)
