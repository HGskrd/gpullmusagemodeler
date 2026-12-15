"""Server-side state management for the GPU/LLM Usage Modeler."""

from __future__ import annotations

import copy
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Concatenate, Optional, ParamSpec, TypeVar

import cloud_policy
from calc import (
    EfficiencyParams,
    avg_dist,
    resolve_spec_runtime,
    valid_strategies,
)
from data import (
    CORPO_CLOUD_DEFAULT,
    DAY_SHAPES,
    DIST_PRESETS,
    EMBEDDING_DOC_BUCKETS,
    EMBEDDING_DOC_PRESETS,
    GPU,
    GPUS,
    INPUT_BUCKETS,
    MODEL_CAPABILITIES,
    MODELS,
    OUTPUT_BUCKETS,
    PROJECT_PRESETS,
    QUALITY_DOMAINS,
    SCALE_MODELS,
    USE_CASE_PREFIX_HIT_RATES,
    Model,
    artifact_precision,
    configured_model,
    default_artifact_id,
    normalize_gpu_count,
    normalize_precision,
    normalize_quality_domain,
    normalize_quality_weights,
    validate_runtime,
    validate_settings,
)
from data.hardware import MAX_GPU_POOLS
from data.task_primitives import normalize_task_count, normalize_task_primitive
from data.use_case_modalities import normalize_workload_kind

_uid_counter = 0
_uid_lock = threading.Lock()
PROJECT_FIELD_BOUNDS = {
    "tokens_day": (0.0, 1e12),  # 0 to 1T tokens/day — generous, the UI enforces slider range
    "wtp_per_m": (0.0, 200.0),  # $/M tokens ceiling
    # Task difficulty ∈ [0,1]. Paired with each model's quality via success_rate() to get a
    # per-(project, model) success probability. Higher = harder task, needs smarter model.
    "difficulty": (0.0, 1.0),
    # Job-level success-rate floor. Candidates whose success_rate(model.quality, difficulty)
    # falls below this are rejected.
    "min_success_rate": (0.50, 1.0),
    "quality_floor": (0.0, 1.0),
    # Latent demand that unlocks only when on-prem $/M drops below the project's unlock threshold.
    "latent_jobs_day": (0.0, 1e12),
    "unlock_price_per_m": (0.0, 200.0),
}
ALLOWED_CAPABILITIES = frozenset(MODEL_CAPABILITIES)
VISIBLE_PLOT_MODES = (
    ("userpareto", "User Pareto"),
    ("usercapacity", "User Capacity"),
    ("processingpareto", "Processing Pareto"),
    ("embedquality", "Embedding Quality"),
    ("asrquality", "ASR Quality"),
    ("decision", "Decision response time"),
    ("caching", "Prompt caching (prototype)"),
)
DEFAULT_PLOT_MODE = VISIBLE_PLOT_MODES[0][0]
LEGACY_PLOT_MODE_REDIRECTS = {"realtime": "asrquality", "embedding": "embedquality"}
ALLOWED_PLOT_MODES = frozenset(mode for mode, _ in VISIBLE_PLOT_MODES)
DEFAULT_DAY_SHAPE = "workday"
ALLOWED_DAY_SHAPES = frozenset(DAY_SHAPES)
AUTO_MODEL_STRATEGIES = (
    (
        "balanced",
        "Best value / GPU",
        "Picks the compatible models that capture the most WTP-weighted workload value per assigned GPU.",
    ),
    (
        "coverage",
        "Most use cases",
        "Prefers models that satisfy the largest number of active use cases and capability gates.",
    ),
    (
        "quality",
        "Highest quality",
        "Prefers the highest effective model quality and SLO margin among models that fit.",
    ),
    (
        "lean",
        "Fewest GPUs",
        "Picks the smallest viable model set and leaves unused GPUs free instead of filling every pool.",
    ),
    (
        "throughput",
        "Most throughput",
        "Prefers smaller active-parameter and token-efficient models after quality gates are met.",
    ),
)
DEFAULT_AUTO_MODEL_STRATEGY = AUTO_MODEL_STRATEGIES[0][0]
AUTO_MODEL_STRATEGY_LABELS = {key: label for key, label, _ in AUTO_MODEL_STRATEGIES}
ALLOWED_AUTO_MODEL_STRATEGIES = frozenset(AUTO_MODEL_STRATEGY_LABELS)
DEFAULT_SCALE_KIND = {
    "model": "linear",
    "label": "Token demand",
    "unit": "M tokens/day",
    "token_multiplier": 1e6,
    "min": 0.0,
    "max": 5000.0,
    "step": 10.0,
    "formula": "millions of tokens/day",
}


def _next_uid() -> int:
    global _uid_counter
    with _uid_lock:
        _uid_counter += 1
        return _uid_counter


def normalize_plot_mode(mode: Optional[str]) -> str:
    if mode in LEGACY_PLOT_MODE_REDIRECTS:
        return LEGACY_PLOT_MODE_REDIRECTS[mode]
    return mode if mode in ALLOWED_PLOT_MODES else DEFAULT_PLOT_MODE


def normalize_day_shape(shape: Optional[str]) -> str:
    return shape if shape in ALLOWED_DAY_SHAPES else DEFAULT_DAY_SHAPE


def normalize_corpo_cloud(name: Optional[str]) -> str:
    return name if name in cloud_policy.corpo_presets() else CORPO_CLOUD_DEFAULT


def normalize_auto_strategy(strategy: Optional[str]) -> str:
    return strategy if strategy in ALLOWED_AUTO_MODEL_STRATEGIES else DEFAULT_AUTO_MODEL_STRATEGY


def _embedding_doc_dist_from_length(seq_len: int) -> list[int]:
    length = max(int(seq_len or 0), 1)
    nearest = min(
        range(len(EMBEDDING_DOC_BUCKETS)),
        key=lambda i: abs(EMBEDDING_DOC_BUCKETS[i].length - length),
    )
    dist = [0] * len(EMBEDDING_DOC_BUCKETS)
    dist[nearest] = 100
    return dist


def normalize_embedding_doc_distribution(state: "PlannerState"):
    dist = getattr(state, "embedding_doc_dist", None)
    if not isinstance(dist, list):
        dist = _embedding_doc_dist_from_length(getattr(state, "task_il", 2048))

    values = []
    for i in range(len(EMBEDDING_DOC_BUCKETS)):
        raw = dist[i] if i < len(dist) else 0
        values.append(max(0, int(raw or 0)))
    if not any(values):
        values = list(EMBEDDING_DOC_PRESETS["Doc"])

    state.embedding_doc_dist = values
    state.embedding_doc_pre = (
        getattr(state, "embedding_doc_pre", "Doc")
        if getattr(state, "embedding_doc_pre", "Doc") in EMBEDDING_DOC_PRESETS
        else ""
    )


_POOL_GPU_CACHE_MAXSIZE = 256
_POOL_GPU_CACHE: OrderedDict[tuple[str, int, float], tuple[GPU, GPU]] = OrderedDict()
_POOL_GPU_CACHE_LOCK = threading.Lock()


def pool_gpu(gpu_type: str, gpus_per_machine: int = 0, network_gbps: float = 0.0) -> GPU:
    """Catalog GPU with a bounded LRU of effective machine/network overrides."""
    base = GPUS[gpu_type]
    if not math.isfinite(network_gbps):
        raise ValueError("Network speed must be finite.")
    size = int(gpus_per_machine) if gpus_per_machine > 0 else base.node_size
    if size == base.node_size and network_gbps <= 0:
        return base
    # The NIC shares the host link, so scale-out cannot beat peer bandwidth.
    bandwidth = (
        min(network_gbps * 1e9 / 8, max(base.scale_up_collective_bw, base.inter_node_bw))
        if network_gbps > 0
        else base.inter_node_bw
    )
    key = (gpu_type, size, bandwidth)
    with _POOL_GPU_CACHE_LOCK:
        cached = _POOL_GPU_CACHE.get(key)
        # Catalog replacements must not reuse a derived GPU from the old entry.
        if cached is None or cached[0] is not base:
            cached = (base, replace(base, node_size=size, inter_node_bw=bandwidth))
            _POOL_GPU_CACHE[key] = cached
        _POOL_GPU_CACHE.move_to_end(key)
        if len(_POOL_GPU_CACHE) > _POOL_GPU_CACHE_MAXSIZE:
            _POOL_GPU_CACHE.popitem(last=False)
        return cached[1]


@dataclass
class GpuPool:
    uid: int
    gpu_type: str
    count: int
    cost_per_gpu_hour: float = 0.0
    country: str = "FR"
    # Zero uses the pool's automatic machine size or the catalog network speed.
    gpus_per_machine: int = 0
    network_gbps_per_gpu: float = 0.0

    @property
    def default_machine_size(self) -> int:
        return min(GPUS[self.gpu_type].node_size, max(1, self.count))

    @property
    def gpu(self) -> GPU:
        size = self.gpus_per_machine if self.gpus_per_machine > 0 else self.default_machine_size
        return pool_gpu(self.gpu_type, size, self.network_gbps_per_gpu)

    @property
    def machine_size(self) -> int:
        return self.gpu.node_size

    @property
    def machine_count(self) -> int:
        return max(1, math.ceil(self.count / max(self.machine_size, 1)))

    @property
    def cost_per_gpu_day(self) -> float:
        return self.cost_per_gpu_hour * 24.0

    @property
    def pool_cost_day(self) -> float:
        return self.cost_per_gpu_day * self.count


@dataclass
class Project:
    """Demand-side input: a workload stream (tokens/day) with a task-difficulty axis and a
    ceiling price ($/M tokens). Drives the internal-market routing. Candidate models are
    scored by success_rate(model.quality, project.difficulty) and filtered by min_success_rate."""

    uid: int
    name: str
    difficulty: float  # ∈ [0,1]; paired with model.quality via success_rate()
    tokens_day: float  # total daily token demand
    wtp_per_m: float  # willingness-to-pay, $/M tokens
    scale_value: Optional[float] = None  # organization-specific scale in the use-case's native unit
    scale_kind: dict[str, Any] = field(default_factory=dict)
    # Built-in use-case definition this instance follows. "custom" means the card owns
    # its definition directly. Scale remains on the instance either way.
    kind_key: str = "custom"
    # Routing family; native stages use their own capacity model and units.
    workload_kind: str = "llm"
    task_primitive: str = "choice"
    questions_per_request: int = 1
    options_per_question: int = 4
    # Fixed volume: ignores the config's company size and tech-savviness multiplier.
    scale_locked: bool = False
    # Batch work runs whenever GPUs are free (it fills the troughs left by interactive
    # traffic); interactive work arrives on `day_shape`.
    batch_eligible: bool = False
    day_shape: str = DEFAULT_DAY_SHAPE
    # Hard capability gates: a model must supply ALL listed capabilities to be eligible.
    requires: frozenset[str] = frozenset()
    # Quality SLO: project rejects any candidate whose success_rate(model.quality, difficulty)
    # falls below this floor.
    min_success_rate: float = 0.85
    # Absolute effective-quality floor. This prevents tiny/uncertain models from clearing very
    # easy tasks only because the sigmoid threshold is low.
    quality_floor: float = 0.0
    # Latent demand — hidden workload that activates smoothly as on-prem $/M falls toward
    # unlock_price_per_m. Only modeled when the state's price_driven_demand is on.
    latent_jobs_day: float = 0.0
    unlock_price_per_m: float = 0.0
    # Catalog-owned empirical prior: share of prompt tokens expected to hit
    # Automatic Prefix Caching for this workload archetype.
    prefix_hit_rate: float = 0.0
    # Per-project input / output length preset. The aggregate state.in_dist / state.out_dist
    # used by calc.py are a demand-weighted blend across all projects' presets.
    in_pre: str = "Chat"
    out_pre: str = "Chat"
    # Benchmark family used to evaluate model fit for this workload. Sparse model-domain
    # anchors fall back to the model's global quality.
    quality_domain: str = "general"
    # Normalized multi-axis model-fit contract. Empty/legacy payloads become a one-hot
    # vector at quality_domain.
    quality_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not self.kind_key:
            self.kind_key = "custom"
        if not isinstance(self.requires, frozenset):
            self.requires = frozenset(c for c in (self.requires or ()) if c in ALLOWED_CAPABILITIES)
        self.workload_kind = normalize_workload_kind(self.workload_kind)
        self.task_primitive = normalize_task_primitive(self.task_primitive)
        self.questions_per_request = normalize_task_count(self.questions_per_request)
        self.options_per_question = max(2, normalize_task_count(self.options_per_question, 4))
        self.difficulty = min(max(float(self.difficulty), 0.0), 1.0)
        self.scale_kind = _normalize_scale_kind({"scale_kind": getattr(self, "scale_kind", {})})
        if getattr(self, "scale_value", None) is None:
            self.scale_value = tokens_to_scale_value(float(self.tokens_day), self.scale_kind)
        else:
            self.scale_value = max(0.0, float(self.scale_value))
            self.tokens_day = scale_value_to_tokens(self.scale_value, self.scale_kind)
        self.tokens_day = _bounded_project_value("tokens_day", self.tokens_day)
        self.scale_value = tokens_to_scale_value(self.tokens_day, self.scale_kind)
        self.quality_floor = min(max(float(getattr(self, "quality_floor", 0.0)), 0.0), 1.0)
        self.day_shape = normalize_day_shape(getattr(self, "day_shape", DEFAULT_DAY_SHAPE))
        self.prefix_hit_rate = min(max(float(getattr(self, "prefix_hit_rate", 0.0)), 0.0), 1.0)
        self.quality_domain = normalize_quality_domain(getattr(self, "quality_domain", "general"))
        self.quality_weights = normalize_quality_weights(
            getattr(self, "quality_weights", None),
            self.quality_domain,
        )
        self.quality_domain = max(
            self.quality_weights,
            key=lambda domain: (self.quality_weights[domain], domain == self.quality_domain),
        )
        if self.in_pre not in DIST_PRESETS:
            self.in_pre = "Chat"
        if self.out_pre not in DIST_PRESETS:
            self.out_pre = "Chat"


@dataclass
class ModelAssignment:
    uid: int
    model_key: str
    gpu_uid: int
    gpu_count: int
    tp: int
    dp: int
    prec: str
    pp: int = 1
    prefill_tp: Optional[int] = None
    prefill_pp: Optional[int] = None
    prefill_dp: Optional[int] = None
    # Speculative decoding: "off" disables it; spec_k == 0 is Auto. Auto is a
    # persisted user choice whose effective k is optimized for the deployment's
    # declared probe concurrency; it must not be rewritten to a profile default.
    spec_method: str = "off"
    spec_k: int = 0
    artifact_id: str = ""
    execution_backend: str = "legacy"
    kv_precision: str = "legacy"
    recurrent_precision: str = "legacy"
    serving_runtime: str = "generic"
    runtime_version: str = ""

    def __post_init__(self):
        self.prec = normalize_precision(self.prec)
        model = MODELS[self.model_key]
        self.artifact_id = self.artifact_id or default_artifact_id(model, self.prec)
        if artifact_precision(model, self.artifact_id) != self.prec:
            raise ValueError("Artifact precision does not match assignment precision.")
        validate_settings(self.execution_backend, self.kv_precision, self.recurrent_precision)
        validate_runtime(self.serving_runtime, self.runtime_version)
        if self.prefill_tp is None:
            self.prefill_tp = self.tp
        if self.prefill_pp is None:
            self.prefill_pp = self.pp
        if self.prefill_dp is None:
            self.prefill_dp = self.dp

    @property
    def model(self) -> Model:
        return configured_model(
            self.model_key,
            self.artifact_id,
            self.execution_backend,
            self.kv_precision,
            self.recurrent_precision,
            self.serving_runtime,
            self.runtime_version,
        )

    @property
    def gpu_spec(self) -> Optional[GPU]:
        return None


def normalize_assignment_spec(am: ModelAssignment) -> None:
    model = MODELS.get(am.model_key)
    allowed = {"off"}
    if model is not None:
        allowed.update(p.method for p in model.speculative_profiles)
        if not model.is_asr_model and not model.is_embedding_model and not model.is_decision_model:
            allowed.add("ngram")
    am.spec_method = str(getattr(am, "spec_method", "off") or "off")
    if am.spec_method not in allowed:
        am.spec_method = "off"
    try:
        am.spec_k = min(max(int(getattr(am, "spec_k", 0)), 0), 32)
    except (TypeError, ValueError):
        am.spec_k = 0
    if am.spec_method == "off":
        am.spec_k = 0
    elif am.spec_k > 0 and model is not None and am.spec_method != "ngram":
        profile = next(
            (p for p in model.speculative_profiles if p.method == am.spec_method),
            None,
        )
        supported_ks = tuple(getattr(profile, "supported_ks", ()) or ())
        if supported_ks and am.spec_k not in supported_ks:
            # Imported scenarios may predate per-profile depth bounds.
            # Preserve the method but migrate the stale manual value to
            # Auto instead of silently snapping to a nearby depth.
            am.spec_k = 0


@dataclass
class PlannerState:
    gpus: list[GpuPool] = field(default_factory=list)
    models: list[ModelAssignment] = field(default_factory=list)
    projects: list[Project] = field(default_factory=list)
    auto_excluded: list[str] = field(default_factory=list)
    auto_mode: bool = False
    auto_strategy: str = DEFAULT_AUTO_MODEL_STRATEGY
    use_case_defs: list[dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(PROJECT_PRESETS)
    )
    in_dist: list[int] = field(default_factory=lambda: list(DIST_PRESETS["Chat"]["in"]))
    out_dist: list[int] = field(default_factory=lambda: list(DIST_PRESETS["Chat"]["out"]))
    in_pre: str = "Chat"
    out_pre: str = "Chat"
    embedding_doc_dist: list[int] = field(
        default_factory=lambda: list(EMBEDDING_DOC_PRESETS["Doc"])
    )
    embedding_doc_pre: str = "Doc"
    mu: float = 0.90
    profiled_non_kv_gb: float = 4.0

    kv_slack: float = 0.02
    moe_imbalance: float = 1.15
    pd_interference: float = 0.0

    prefill_bw_eff: float = 0.80
    prefill_comp_eff: float = 0.75
    prefill_overhead: float = 0.08
    prefill_paged_oh: float = 0.10
    prefill_ar_overlap: float = 0.30

    decode_bw_eff: float = 0.80
    decode_comp_eff: float = 0.75
    decode_overhead: float = 0.08
    decode_paged_oh: float = 0.10
    decode_ar_overlap: float = 0.30
    decode_sched_budget: int = 16384

    # Derived prompt-token-weighted average of project-level empirical priors.
    # Kept on the state because shared capacity/topology views consume one blend.
    prefix_hit_rate: float = 0.0
    # Global per-token acceptance override for speculative decoding;
    # 0.0 means use each profile's acceptance_alpha.
    spec_acceptance: float = 0.0
    task_il: int = 2048
    task_ol: int = 32
    mode: str = DEFAULT_PLOT_MODE
    projection_day_shape: str = DEFAULT_DAY_SHAPE
    # Which corpo cloud catalog projects can spill to. "current" = today's procurement reality;
    # "advocated" = what we'd unlock by getting more vendors approved (drives the demand-
    # destruction story when no compatible cloud exists).
    corpo_cloud: str = CORPO_CLOUD_DEFAULT
    # False scores demand at baseline only, ignoring latent demand the deployment's
    # prices would activate. Compare mode sets it on both configs so A and B are
    # judged against identical demand ("equal demand").
    projection_include_latent: bool = True
    # Off (default, hardware sizing): demand is the workload entered; local GPUs serve
    # whatever they can, and leftovers go to cloud when a qualifying model exists.
    # On (internal chargeback): latent demand activates with the internal price and use
    # cases are only served at prices within their willingness to pay.
    price_driven_demand: bool = False
    # Global demand knob. Use-case volumes are entered for a COMPANY_SIZE_REFERENCE-person
    # company at typical tech-savviness; unlocked use cases scale by size and savviness.
    company_size: int = 100
    tech_savviness: str = "typical"
    # False models a deployment with no cloud fallback: demand the GPUs cannot serve is lost.
    cloud_enabled: bool = False
    # Monotonic process-local version used to invalidate derived presentation
    # caches. It is intentionally omitted from exported scenario JSON.
    revision: int = field(default=0, compare=False)

    def __setattr__(self, name: str, value: Any) -> None:
        """Bump the revision when a public top-level setting actually changes."""
        if name == "revision" or name.startswith("_") or not hasattr(self, "revision"):
            object.__setattr__(self, name, value)
            return
        previous = getattr(self, name, None)
        object.__setattr__(self, name, value)
        if previous != value:
            self.touch()

    def touch(self) -> int:
        """Invalidate values derived from nested/list state mutations."""
        next_revision = int(getattr(self, "revision", 0)) + 1
        object.__setattr__(self, "revision", next_revision)
        return next_revision

    def __post_init__(self):
        self.mode = normalize_plot_mode(self.mode)
        self.projection_day_shape = normalize_day_shape(self.projection_day_shape)
        self.corpo_cloud = normalize_corpo_cloud(self.corpo_cloud)
        self.auto_strategy = normalize_auto_strategy(self.auto_strategy)
        try:
            self.spec_acceptance = min(max(float(self.spec_acceptance), 0.0), 0.99)
        except (TypeError, ValueError):
            self.spec_acceptance = 0.0
        for am in self.models:
            normalize_assignment_spec(am)
        if self.projects:
            _sync_aggregate_distribution(self)

    @property
    def prefill_efficiency(self) -> EfficiencyParams:
        return EfficiencyParams(
            bw_eff=self.prefill_bw_eff,
            comp_eff=self.prefill_comp_eff,
            overhead=self.prefill_overhead,
            kv_slack=self.kv_slack,
            paged_oh=self.prefill_paged_oh,
            ar_overlap=self.prefill_ar_overlap,
            moe_imbalance=self.moe_imbalance,
            pd_interference=self.pd_interference,
        )

    @property
    def decode_efficiency(self) -> EfficiencyParams:
        return EfficiencyParams(
            bw_eff=self.decode_bw_eff,
            comp_eff=self.decode_comp_eff,
            overhead=self.decode_overhead,
            kv_slack=self.kv_slack,
            paged_oh=self.decode_paged_oh,
            ar_overlap=self.decode_ar_overlap,
            moe_imbalance=self.moe_imbalance,
            sched_budget=self.decode_sched_budget,
            pd_interference=self.pd_interference,
        )

    def find_gpu(self, uid: int) -> Optional[GpuPool]:
        return next((g for g in self.gpus if g.uid == uid), None)

    def find_model(self, uid: int) -> Optional[ModelAssignment]:
        return next((m for m in self.models if m.uid == uid), None)

    def used_gpu_for_pool(self, gpu_uid: int) -> int:
        return sum(m.gpu_count for m in self.models if m.gpu_uid == gpu_uid)

    def free_gpu_for_pool(self, gpu_uid: int) -> int:
        gp = self.find_gpu(gpu_uid)
        return gp.count - self.used_gpu_for_pool(gpu_uid) if gp else 0

    def find_project(self, uid: int) -> Optional[Project]:
        return next((p for p in self.projects if p.uid == uid), None)


_MutationArgs = ParamSpec("_MutationArgs")
_MutationResult = TypeVar("_MutationResult")


def bumps_revision(
    function: Callable[Concatenate[PlannerState, _MutationArgs], _MutationResult],
) -> Callable[Concatenate[PlannerState, _MutationArgs], _MutationResult]:
    """Ensure mutators of nested dataclasses and lists invalidate state caches."""

    @wraps(function)
    def wrapped(
        state: PlannerState, *args: _MutationArgs.args, **kwargs: _MutationArgs.kwargs
    ) -> _MutationResult:
        before = state.revision
        result = function(state, *args, **kwargs)
        if state.revision == before:
            state.touch()
        return result

    # Marker read by test_revision_cache so a new mutator that forgets this
    # decorator fails the suite instead of silently serving stale cached JSON.
    wrapped.__bumps_revision__ = True  # type: ignore[attr-defined]
    return wrapped


DEFAULT_SCENARIO_PATH = Path(__file__).with_name("default_scenario.json")
_default_scenario_factory: Optional[
    Callable[[], tuple["PlannerState", Optional["PlannerState"]]]
] = None


def configure_default_scenario_factory(
    factory: Callable[[], tuple[PlannerState, Optional[PlannerState]]],
) -> None:
    global _default_scenario_factory
    _default_scenario_factory = factory


def create_default_scenario() -> tuple[PlannerState, Optional[PlannerState]]:
    """Return fresh validated A/B states through the configured application service."""
    if _default_scenario_factory is None:
        raise RuntimeError("Default scenario service has not been configured.")
    return _default_scenario_factory()


def _find_preset(key: str) -> Optional[dict]:
    return next((p for p in PROJECT_PRESETS if p["key"] == key), None)


def _slugify_key(value: str, fallback: str = "use_case") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")
    return slug or fallback


def _unique_use_case_key(state: PlannerState, base: str) -> str:
    existing = {str(d.get("key", "")) for d in get_use_case_defs(state)}
    key = _slugify_key(base)
    if key not in existing:
        return key
    i = 2
    while f"{key}_{i}" in existing:
        i += 1
    return f"{key}_{i}"


def _payload_optional_float(source: dict, key: str) -> Optional[float]:
    try:
        value = source.get(key)
    except AttributeError:
        return None
    if value in (None, ""):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _positive_payload_float(source: dict, key: str, default: float) -> float:
    value = _payload_optional_float(source, key)
    if value is None or value <= 0.0:
        return float(default)
    return float(value)


def _normalize_scale_kind(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = raw if isinstance(raw, dict) else {}
    nested = raw.get("scale_kind") if isinstance(raw.get("scale_kind"), dict) else {}
    source = {**nested}
    for flat_key, nested_key in (
        ("scale_model", "model"),
        ("scale_label", "label"),
        ("scale_unit", "unit"),
        ("scale_formula", "formula"),
        ("scale_token_multiplier", "token_multiplier"),
        ("tokens_per_scale_unit", "token_multiplier"),
        ("scale_min", "min"),
        ("scale_max", "max"),
        ("scale_step", "step"),
    ):
        if flat_key in raw and nested_key not in source:
            source[nested_key] = raw[flat_key]

    model = str(source.get("model") or DEFAULT_SCALE_KIND["model"]).strip()
    if model not in SCALE_MODELS:
        model = "custom"
    unit = (
        str(source.get("unit") or DEFAULT_SCALE_KIND["unit"]).strip()[:48]
        or DEFAULT_SCALE_KIND["unit"]
    )
    label = str(source.get("label") or "Scale").strip()[:48] or "Scale"
    formula = str(
        source.get("formula") or raw.get("scale_hint") or DEFAULT_SCALE_KIND["formula"]
    ).strip()[:180]
    token_multiplier = _positive_payload_float(
        source, "token_multiplier", DEFAULT_SCALE_KIND["token_multiplier"]
    )
    min_value = _payload_optional_float(source, "min")
    max_value = _payload_optional_float(source, "max")
    step = _positive_payload_float(source, "step", DEFAULT_SCALE_KIND["step"])
    if min_value is None:
        min_value = float(DEFAULT_SCALE_KIND["min"])
    if max_value is None or max_value <= min_value:
        max_value = max(float(DEFAULT_SCALE_KIND["max"]), min_value + step)
    return {
        "model": model,
        "label": label,
        "unit": unit,
        "token_multiplier": token_multiplier,
        "min": float(min_value),
        "max": float(max_value),
        "step": float(step),
        "formula": formula,
    }


def scale_value_to_tokens(scale_value: float, scale_kind: dict[str, Any] | None) -> float:
    kind = _normalize_scale_kind({"scale_kind": scale_kind or {}})
    value = max(0.0, float(scale_value or 0.0))
    factor = max(float(kind["token_multiplier"]), 0.0)
    if kind["model"] == "quadratic":
        return value * value * factor
    return value * factor


def tokens_to_scale_value(tokens_day: float, scale_kind: dict[str, Any] | None) -> float:
    kind = _normalize_scale_kind({"scale_kind": scale_kind or {}})
    tokens = max(0.0, float(tokens_day or 0.0))
    factor = max(float(kind["token_multiplier"]), 1e-9)
    if kind["model"] == "quadratic":
        return math.sqrt(tokens / factor)
    return tokens / factor


def scale_decimals(scale_kind: dict[str, Any] | None) -> int:
    step = _normalize_scale_kind({"scale_kind": scale_kind or {}})["step"]
    if step >= 1:
        return 0
    text = f"{step:.6f}".rstrip("0")
    return max(0, len(text.partition(".")[2]))


def format_scale_value(value: float, scale_kind: dict[str, Any] | None = None) -> str:
    decimals = scale_decimals(scale_kind)
    return f"{float(value):.{decimals}f}"


def project_scale_config(state: PlannerState, proj: Project) -> dict[str, Any]:
    preset = _find_use_case_def(state, getattr(proj, "kind_key", "custom"))
    kind = preset.get("scale_kind") if preset else getattr(proj, "scale_kind", {})
    kind = _normalize_scale_kind({"scale_kind": kind})
    value = getattr(proj, "scale_value", None)
    if value is None:
        value = tokens_to_scale_value(getattr(proj, "tokens_day", 0.0), kind)
    max_value = max(float(kind["max"]), float(value or 0.0))
    return {
        **kind,
        "value": float(value or 0.0),
        "display_value": format_scale_value(float(value or 0.0), kind),
        "decimals": scale_decimals(kind),
        "max": max_value,
        "model_label": SCALE_MODELS.get(kind["model"], SCALE_MODELS["custom"]),
    }


def _bounded_def_value(field_name: str, value: float) -> float:
    return _bounded_project_value(field_name, value)


def _coerce_requires(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        values = (value,)
    elif value is None:
        values = ()
    elif isinstance(value, (list, tuple, set, frozenset)) and all(
        isinstance(c, str) for c in value
    ):
        values = value
    else:
        raise ValueError("requires must be a string or a collection of capability strings.")
    return tuple(c for c in values if c in ALLOWED_CAPABILITIES)


def _normalize_use_case_def(raw: dict[str, Any], fallback_key: str | None = None) -> dict[str, Any]:
    base_key = str(raw.get("key") or fallback_key or raw.get("name") or "use_case")
    name = str(raw.get("name") or base_key.replace("_", " ").title()).strip()[:80] or "Use case"
    in_pre = str(raw.get("in_pre", "Chat"))
    out_pre = str(raw.get("out_pre", "Chat"))
    preset_fallback = _find_preset(_slugify_key(base_key))
    prefix_default = (
        float(preset_fallback.get("prefix_hit_rate", 0.0))
        if preset_fallback is not None
        else float(USE_CASE_PREFIX_HIT_RATES.get(_slugify_key(base_key), 0.0))
    )
    has_scale_metadata = "scale_kind" in raw or any(
        key in raw
        for key in (
            "scale_model",
            "scale_label",
            "scale_unit",
            "scale_formula",
            "scale_token_multiplier",
        )
    )
    scale_source = raw if has_scale_metadata or preset_fallback is None else preset_fallback
    scale_kind = _normalize_scale_kind(scale_source)
    raw_tokens_day = _bounded_def_value("tokens_day", _payload_float(raw, "tokens_day", 500e6))
    scale_payload = raw.get("scale") if isinstance(raw.get("scale"), dict) else {}
    scale_value = _payload_optional_float(raw, "scale_value")
    if scale_value is None:
        scale_value = _payload_optional_float(scale_payload, "value")
    if scale_value is None:
        scale_value = tokens_to_scale_value(raw_tokens_day, scale_kind)
    scale_kind["max"] = max(float(scale_kind["max"]), float(scale_value))
    return {
        "key": _slugify_key(base_key),
        "name": name,
        "difficulty": _bounded_def_value("difficulty", _payload_float(raw, "difficulty", 0.3)),
        "tokens_day": _bounded_def_value(
            "tokens_day", scale_value_to_tokens(scale_value, scale_kind)
        ),
        "scale_value": max(0.0, float(scale_value)),
        "scale_kind": scale_kind,
        "wtp_per_m": _bounded_def_value("wtp_per_m", _payload_float(raw, "wtp_per_m", 1.0)),
        "workload_kind": normalize_workload_kind(raw.get("workload_kind", "llm")),
        "task_primitive": normalize_task_primitive(raw.get("task_primitive")),
        "questions_per_request": normalize_task_count(raw.get("questions_per_request")),
        "options_per_question": max(2, normalize_task_count(raw.get("options_per_question"), 4)),
        "requires": _coerce_requires(raw.get("requires", ())),
        "min_success_rate": _bounded_def_value(
            "min_success_rate", _payload_float(raw, "min_success_rate", 0.85)
        ),
        "quality_floor": _bounded_def_value(
            "quality_floor", _payload_float(raw, "quality_floor", 0.0)
        ),
        "quality_domain": normalize_quality_domain(
            raw.get(
                "quality_domain",
                preset_fallback.get("quality_domain", "general")
                if preset_fallback is not None
                else "general",
            )
        ),
        "quality_weights": normalize_quality_weights(
            raw.get(
                "quality_weights",
                preset_fallback.get("quality_weights") if preset_fallback is not None else None,
            ),
            raw.get(
                "quality_domain",
                preset_fallback.get("quality_domain", "general")
                if preset_fallback is not None
                else "general",
            ),
        ),
        "batch_eligible": bool(raw.get("batch_eligible", False)),
        "latent_jobs_day": _bounded_def_value(
            "latent_jobs_day", _payload_float(raw, "latent_jobs_day", 0.0)
        ),
        "unlock_price_per_m": _bounded_def_value(
            "unlock_price_per_m", _payload_float(raw, "unlock_price_per_m", 0.0)
        ),
        "prefix_hit_rate": min(
            max(_payload_float(raw, "prefix_hit_rate", prefix_default), 0.0), 1.0
        ),
        "in_pre": in_pre if in_pre in DIST_PRESETS else "Chat",
        "out_pre": out_pre if out_pre in DIST_PRESETS else "Chat",
        "scale_hint": str(raw.get("scale_hint", "")).strip()[:240],
    }


# Normalization is idempotent but not cheap: templates resolve use-case defs
# hundreds of times per render, and re-normalizing the whole library per lookup
# dominated request time. _UCD_CACHE_ATTR holds (normalized_list, key_index) and
# is only trusted while it still points at the exact list on the state, so
# replacing state.use_case_defs invalidates it implicitly. Mutating a def in
# place does not, so those call sites invalidate explicitly.
# The attribute is deliberately not a dataclass field: asdict() must not carry
# it into snapshots or exported scenarios.
_UCD_CACHE_ATTR = "_use_case_defs_cache"


def invalidate_use_case_defs(state: PlannerState) -> None:
    """Force the next use-case def read to re-normalize."""
    try:
        delattr(state, _UCD_CACHE_ATTR)
    except AttributeError:
        pass


def _use_case_def_index(state: PlannerState) -> dict[str, dict[str, Any]]:
    cached = getattr(state, _UCD_CACHE_ATTR, None)
    if cached is not None and cached[0] is state.use_case_defs:
        return cached[1]
    normalize_use_case_defs(state)
    return getattr(state, _UCD_CACHE_ATTR)[1]


def normalize_use_case_defs(state: PlannerState):
    cached = getattr(state, _UCD_CACHE_ATTR, None)
    if cached is not None and cached[0] is state.use_case_defs:
        return

    raw_defs = getattr(state, "use_case_defs", None)
    if not isinstance(raw_defs, list) or not raw_defs:
        raw_defs = copy.deepcopy(PROJECT_PRESETS)

    normalized = []
    seen = set()
    for idx, raw in enumerate(raw_defs):
        if not isinstance(raw, dict):
            continue
        item = _normalize_use_case_def(raw, fallback_key=f"use_case_{idx + 1}")
        base_key = item["key"]
        if base_key in seen:
            i = 2
            while f"{base_key}_{i}" in seen:
                i += 1
            item["key"] = f"{base_key}_{i}"
        seen.add(item["key"])
        normalized.append(item)

    state.use_case_defs = normalized or copy.deepcopy(PROJECT_PRESETS)
    setattr(
        state,
        _UCD_CACHE_ATTR,
        (state.use_case_defs, {d["key"]: d for d in state.use_case_defs}),
    )


def get_use_case_defs(state: PlannerState) -> list[dict[str, Any]]:
    normalize_use_case_defs(state)
    return state.use_case_defs


def _find_use_case_def(state: PlannerState, key: str) -> Optional[dict[str, Any]]:
    return _use_case_def_index(state).get(key)


def _apply_preset_definition(proj: Project, preset: dict, preserve_scale: bool = True):
    old_kind = getattr(proj, "kind_key", "custom")
    tokens_day = proj.tokens_day
    scale_value = getattr(proj, "scale_value", None)
    latent_jobs_day = proj.latent_jobs_day
    scale_kind = _normalize_scale_kind(preset)

    proj.kind_key = str(preset["key"])
    proj.name = str(preset["name"])
    proj.difficulty = float(preset["difficulty"])
    proj.wtp_per_m = float(preset["wtp_per_m"])
    proj.scale_kind = copy.deepcopy(scale_kind)
    proj.workload_kind = normalize_workload_kind(preset.get("workload_kind"))
    proj.task_primitive = normalize_task_primitive(preset.get("task_primitive"))
    proj.questions_per_request = normalize_task_count(preset.get("questions_per_request"))
    proj.options_per_question = max(2, normalize_task_count(preset.get("options_per_question"), 4))
    # When the demand arrives is the row's own choice (the "When" column). The
    # definition only seeds it when the row takes this kind, so re-syncing
    # definitions on every request does not undo the user's pick.
    if old_kind != preset["key"]:
        proj.batch_eligible = bool(preset.get("batch_eligible", False))
        proj.day_shape = normalize_day_shape(preset.get("day_shape", DEFAULT_DAY_SHAPE))
    proj.requires = frozenset(preset.get("requires", ()))
    proj.min_success_rate = float(preset.get("min_success_rate", 0.85))
    proj.quality_floor = float(preset.get("quality_floor", 0.0))
    proj.quality_domain = normalize_quality_domain(preset.get("quality_domain", "general"))
    proj.quality_weights = normalize_quality_weights(
        preset.get("quality_weights"),
        proj.quality_domain,
    )
    proj.unlock_price_per_m = float(preset.get("unlock_price_per_m", 0.0))
    proj.prefix_hit_rate = min(max(float(preset.get("prefix_hit_rate", 0.0)), 0.0), 1.0)
    proj.in_pre = str(preset.get("in_pre", "Chat"))
    proj.out_pre = str(preset.get("out_pre", "Chat"))
    if preserve_scale:
        if old_kind == preset["key"] and scale_value is not None:
            proj.scale_value = max(0.0, float(scale_value))
        else:
            proj.scale_value = tokens_to_scale_value(tokens_day, scale_kind)
        proj.tokens_day = scale_value_to_tokens(proj.scale_value, scale_kind)
        proj.latent_jobs_day = latent_jobs_day
    else:
        proj.scale_value = float(
            preset.get(
                "scale_value",
                tokens_to_scale_value(preset.get("tokens_day", tokens_day), scale_kind),
            )
        )
        proj.tokens_day = scale_value_to_tokens(proj.scale_value, scale_kind)
        proj.latent_jobs_day = float(preset.get("latent_jobs_day", latent_jobs_day))
    proj.__post_init__()


def _add_project_from_preset(state: PlannerState, preset_key: str) -> Optional[Project]:
    preset = _find_use_case_def(state, preset_key)
    if preset is None:
        return None
    scale_kind = _normalize_scale_kind(preset)
    scale_value = float(
        preset.get(
            "scale_value", tokens_to_scale_value(preset.get("tokens_day", 500e6), scale_kind)
        )
    )
    proj = Project(
        uid=_next_uid(),
        name=preset["name"],
        difficulty=float(preset["difficulty"]),
        tokens_day=scale_value_to_tokens(scale_value, scale_kind),
        wtp_per_m=float(preset["wtp_per_m"]),
        scale_value=scale_value,
        scale_kind=copy.deepcopy(scale_kind),
        kind_key=str(preset["key"]),
        workload_kind=normalize_workload_kind(preset.get("workload_kind")),
        task_primitive=normalize_task_primitive(preset.get("task_primitive")),
        questions_per_request=normalize_task_count(preset.get("questions_per_request")),
        options_per_question=max(2, normalize_task_count(preset.get("options_per_question"), 4)),
        batch_eligible=bool(preset.get("batch_eligible", False)),
        requires=frozenset(preset.get("requires", ())),
        min_success_rate=float(preset.get("min_success_rate", 0.85)),
        quality_floor=float(preset.get("quality_floor", 0.0)),
        quality_domain=normalize_quality_domain(preset.get("quality_domain", "general")),
        quality_weights=normalize_quality_weights(
            preset.get("quality_weights"),
            preset.get("quality_domain", "general"),
        ),
        latent_jobs_day=float(preset.get("latent_jobs_day", 0.0)),
        unlock_price_per_m=float(preset.get("unlock_price_per_m", 0.0)),
        prefix_hit_rate=float(preset.get("prefix_hit_rate", 0.0)),
        in_pre=str(preset.get("in_pre", "Chat")),
        out_pre=str(preset.get("out_pre", "Chat")),
    )
    state.projects.append(proj)
    _sync_aggregate_distribution(state)
    return proj


@bumps_revision
def add_project(state: PlannerState, preset_key: Optional[str] = None) -> Project:
    if preset_key:
        proj = _add_project_from_preset(state, preset_key)
        if proj is not None:
            return proj
    # Fallback blank project
    scale_kind = copy.deepcopy(DEFAULT_SCALE_KIND)
    proj = Project(
        uid=_next_uid(),
        name="New use case",
        difficulty=0.3,
        tokens_day=500e6,
        wtp_per_m=1.0,
        scale_value=tokens_to_scale_value(500e6, scale_kind),
        scale_kind=scale_kind,
        kind_key="custom",
        batch_eligible=False,
        requires=frozenset(),
        min_success_rate=0.85,
        quality_floor=0.0,
        quality_domain="general",
        quality_weights={"general": 1.0},
        latent_jobs_day=0.0,
        unlock_price_per_m=0.0,
        prefix_hit_rate=0.0,
        in_pre="Chat",
        out_pre="Chat",
    )
    state.projects.append(proj)
    _sync_aggregate_distribution(state)
    return proj


@bumps_revision
def set_project_kind(state: PlannerState, project_uid: int, kind_key: str):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    if kind_key == "custom":
        proj.kind_key = "custom"
        return
    preset = _find_use_case_def(state, kind_key)
    if preset is None:
        return
    _apply_preset_definition(proj, preset, preserve_scale=True)
    _sync_aggregate_distribution(state)


@bumps_revision
def remove_project(state: PlannerState, project_uid: int):
    state.projects = [p for p in state.projects if p.uid != project_uid]
    _sync_aggregate_distribution(state)


@bumps_revision
def set_project_field(state: PlannerState, project_uid: int, field_name: str, value: float):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    bounds = PROJECT_FIELD_BOUNDS.get(field_name)
    if not bounds:
        return
    lo, hi = bounds
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite.")
    if (
        field_name not in {"tokens_day", "latent_jobs_day"}
        and _find_use_case_def(state, proj.kind_key) is not None
    ):
        proj.kind_key = "custom"
    setattr(proj, field_name, min(max(numeric, lo), hi))
    if field_name == "tokens_day":
        proj.scale_value = tokens_to_scale_value(proj.tokens_day, getattr(proj, "scale_kind", {}))
        _sync_aggregate_distribution(state)


@bumps_revision
def set_project_scale_value(state: PlannerState, project_uid: int, value: float):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    # Validate before touching the project: a half-applied edit would leave a
    # non-finite scale on the state and fail every later request for the scope.
    numeric = float(value or 0.0)
    if not math.isfinite(numeric):
        raise ValueError("scale_value must be finite.")
    scale_config = project_scale_config(state, proj)
    scale_kind = {
        k: scale_config[k]
        for k in ("model", "label", "unit", "token_multiplier", "min", "max", "step", "formula")
    }
    tokens_day = _bounded_project_value(
        "tokens_day", scale_value_to_tokens(max(0.0, numeric), scale_kind)
    )
    proj.scale_kind = scale_kind
    proj.tokens_day = tokens_day
    proj.scale_value = tokens_to_scale_value(tokens_day, scale_kind)
    _sync_aggregate_distribution(state)


@bumps_revision
def set_project_dist_preset(state: PlannerState, project_uid: int, kind: str, preset_key: str):
    proj = state.find_project(project_uid)
    if proj is None or preset_key not in DIST_PRESETS:
        return
    proj.kind_key = "custom"
    if kind == "in":
        proj.in_pre = preset_key
    elif kind == "out":
        proj.out_pre = preset_key
    _sync_aggregate_distribution(state)


def _sync_aggregate_distribution(state: "PlannerState"):
    """Recompute shared workload shape and empirical prefix reuse.

    Input/output distributions are demand-weighted. Prefix reuse is weighted by
    prompt-token volume because it represents cached prompt tokens, not requests
    or total input-plus-output demand.
    """
    in_len = len(INPUT_BUCKETS)
    out_len = len(OUTPUT_BUCKETS)
    in_agg = [0.0] * in_len
    out_agg = [0.0] * out_len
    total = 0.0
    prefix_weighted = 0.0
    prompt_tokens = 0.0
    for p in state.projects:
        if p.workload_kind != "llm":
            continue
        w = max(float(p.tokens_day), 0.0)
        if w <= 0.0:
            continue
        in_preset = DIST_PRESETS.get(p.in_pre) or DIST_PRESETS["Chat"]
        out_preset = DIST_PRESETS.get(p.out_pre) or DIST_PRESETS["Chat"]
        mean_in = max(float(avg_dist(in_preset["in"], INPUT_BUCKETS)), 0.0)
        mean_out = max(float(avg_dist(out_preset["out"], OUTPUT_BUCKETS)), 0.0)
        request_tokens = mean_in + mean_out
        prompt_weight = w * mean_in / request_tokens if request_tokens > 0 else 0.0
        prefix_weighted += prompt_weight * min(
            max(float(getattr(p, "prefix_hit_rate", 0.0)), 0.0), 1.0
        )
        prompt_tokens += prompt_weight
        for i in range(in_len):
            in_agg[i] += w * float(in_preset["in"][i])
        for i in range(out_len):
            out_agg[i] += w * float(out_preset["out"][i])
        total += w
    if total <= 0.0:
        state.prefix_hit_rate = 0.0
        return
    s_in = sum(in_agg)
    s_out = sum(out_agg)
    if s_in > 0.0:
        state.in_dist = [max(0, int(round(100 * x / s_in))) for x in in_agg]
    if s_out > 0.0:
        state.out_dist = [max(0, int(round(100 * x / s_out))) for x in out_agg]
    state.prefix_hit_rate = prefix_weighted / prompt_tokens if prompt_tokens > 0 else 0.0


@bumps_revision
def set_project_name(state: PlannerState, project_uid: int, name: str):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    proj.kind_key = "custom"
    proj.name = (name or "").strip()[:60] or proj.name


@bumps_revision
def set_project_batch_eligible(state: PlannerState, project_uid: int, value: bool):
    proj = state.find_project(project_uid)
    if proj is None:
        return
    proj.batch_eligible = bool(value)


@bumps_revision
def set_project_capability(state: PlannerState, project_uid: int, capability: str, required: bool):
    proj = state.find_project(project_uid)
    if proj is None or capability not in ALLOWED_CAPABILITIES:
        return
    proj.kind_key = "custom"
    if required:
        proj.requires = proj.requires | {capability}
    else:
        proj.requires = proj.requires - {capability}


def _sync_projects_from_use_case_defs(state: PlannerState):
    for proj in state.projects:
        if getattr(proj, "kind_key", "custom") == "custom":
            continue
        preset = _find_use_case_def(state, proj.kind_key)
        if preset is None:
            proj.kind_key = "custom"
            continue
        _apply_preset_definition(proj, preset, preserve_scale=True)
    _sync_aggregate_distribution(state)


@bumps_revision
def add_use_case_def(state: PlannerState) -> dict[str, Any]:
    key = _unique_use_case_key(state, "new_use_case")
    item = _normalize_use_case_def(
        {
            "key": key,
            "name": "New use case",
            "difficulty": 0.3,
            "tokens_day": 500e6,
            "scale_value": 500,
            "scale_kind": copy.deepcopy(DEFAULT_SCALE_KIND),
            "wtp_per_m": 1.0,
            "requires": (),
            "min_success_rate": 0.85,
            "quality_floor": 0.0,
            "quality_domain": "general",
            "quality_weights": {"general": 1.0},
            "batch_eligible": False,
            "latent_jobs_day": 0.0,
            "unlock_price_per_m": 0.0,
            "prefix_hit_rate": 0.0,
            "in_pre": "Chat",
            "out_pre": "Chat",
            "scale_hint": "Set this from the organization's real usage driver.",
        }
    )
    # Appending mutates the list in place, so the cached index would miss the
    # new key without an explicit invalidation.
    state.use_case_defs.append(item)
    invalidate_use_case_defs(state)
    return item


@bumps_revision
def remove_use_case_def(state: PlannerState, key: str):
    get_use_case_defs(state)
    state.use_case_defs = [d for d in state.use_case_defs if d["key"] != key]
    for proj in state.projects:
        if getattr(proj, "kind_key", "custom") == key:
            proj.kind_key = "custom"


def _set_use_case_scale_kind_field(item: dict[str, Any], field_name: str, value: Any):
    scale_kind = _normalize_scale_kind(item)
    if field_name == "scale_model":
        model = str(value or "").strip()
        scale_kind["model"] = model if model in SCALE_MODELS else "custom"
    elif field_name == "scale_label":
        scale_kind["label"] = str(value or "").strip()[:48] or scale_kind["label"]
    elif field_name == "scale_unit":
        scale_kind["unit"] = str(value or "").strip()[:48] or scale_kind["unit"]
    elif field_name == "scale_formula":
        scale_kind["formula"] = str(value or "").strip()[:180] or scale_kind["formula"]
    elif field_name == "scale_token_multiplier":
        scale_kind["token_multiplier"] = max(1e-9, float(value or scale_kind["token_multiplier"]))
    elif field_name == "scale_max":
        scale_kind["max"] = max(
            float(value or scale_kind["max"]), float(scale_kind["min"]) + float(scale_kind["step"])
        )
    elif field_name == "scale_step":
        scale_kind["step"] = max(1e-9, float(value or scale_kind["step"]))
    else:
        return
    item["scale_kind"] = scale_kind
    item["tokens_day"] = _bounded_def_value(
        "tokens_day",
        scale_value_to_tokens(float(item.get("scale_value", 0.0)), scale_kind),
    )


@bumps_revision
def set_use_case_def_field(state: PlannerState, key: str, field_name: str, value: Any):
    item = _find_use_case_def(state, key)
    if item is None:
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite.")
    # The definition is edited in place, so restore it if a later bound check
    # rejects the edit; a half-applied definition would poison every project
    # that follows it.
    snapshot = copy.deepcopy(item)
    try:
        _edit_use_case_def(state, item, key, field_name, value)
    except Exception:
        item.clear()
        item.update(snapshot)
        invalidate_use_case_defs(state)
        raise


def _edit_use_case_def(
    state: PlannerState, item: dict[str, Any], key: str, field_name: str, value: Any
) -> None:
    if field_name == "name":
        item["name"] = str(value or "").strip()[:80] or item["name"]
    elif field_name == "scale_hint":
        item["scale_hint"] = str(value or "").strip()[:240]
    elif field_name == "scale_value":
        item["scale_value"] = max(0.0, float(value or 0.0))
        item["tokens_day"] = _bounded_def_value(
            "tokens_day", scale_value_to_tokens(item["scale_value"], item.get("scale_kind", {}))
        )
    elif field_name in {
        "scale_model",
        "scale_label",
        "scale_unit",
        "scale_formula",
        "scale_token_multiplier",
        "scale_max",
        "scale_step",
    }:
        _set_use_case_scale_kind_field(item, field_name, value)
    elif field_name == "batch_eligible":
        item["batch_eligible"] = bool(value)
        # An explicit library edit is pushed to the rows of that kind.
        for proj in state.projects:
            if getattr(proj, "kind_key", "custom") == key:
                proj.batch_eligible = bool(value)
    elif field_name == "task_primitive":
        item[field_name] = normalize_task_primitive(value)
    elif field_name in {"questions_per_request", "options_per_question"}:
        item[field_name] = max(
            2 if field_name == "options_per_question" else 1, normalize_task_count(value)
        )
    elif field_name == "workload_kind":
        item["workload_kind"] = normalize_workload_kind(value)
    elif field_name == "quality_domain":
        item["quality_domain"] = normalize_quality_domain(value)
        item["quality_weights"] = {item["quality_domain"]: 1.0}
    elif field_name.startswith("quality_weight_"):
        domain = field_name.removeprefix("quality_weight_")
        if domain not in QUALITY_DOMAINS:
            return
        target = min(max(0.0, float(value or 0.0)), 1.0)
        weights = normalize_quality_weights(
            item.get("quality_weights"),
            item.get("quality_domain", "general"),
        )
        others = {key: weight for key, weight in weights.items() if key != domain}
        other_total = sum(others.values())
        if target >= 1.0 or other_total <= 0:
            weights = {domain: 1.0}
        else:
            scale = (1.0 - target) / other_total
            weights = {key: weight * scale for key, weight in others.items()}
            if target > 0:
                weights[domain] = target
        item["quality_weights"] = normalize_quality_weights(
            weights, item.get("quality_domain", "general")
        )
        item["quality_domain"] = max(item["quality_weights"], key=item["quality_weights"].get)
    elif field_name in PROJECT_FIELD_BOUNDS:
        item[field_name] = _bounded_def_value(field_name, float(value or 0.0))
        if field_name == "tokens_day":
            item["scale_value"] = tokens_to_scale_value(
                item["tokens_day"], item.get("scale_kind", {})
            )
    elif field_name == "in_pre" and value in DIST_PRESETS:
        item["in_pre"] = str(value)
    elif field_name == "out_pre" and value in DIST_PRESETS:
        item["out_pre"] = str(value)
    else:
        return
    # The def was edited in place, so re-normalize before syncing projects: a
    # raised scale_value has to widen scale_kind["max"] first.
    invalidate_use_case_defs(state)
    _sync_projects_from_use_case_defs(state)


@bumps_revision
def set_use_case_def_capability(state: PlannerState, key: str, capability: str, required: bool):
    item = _find_use_case_def(state, key)
    if item is None or capability not in ALLOWED_CAPABILITIES:
        return
    caps = set(item.get("requires", ()))
    if required:
        caps.add(capability)
    else:
        caps.discard(capability)
    item["requires"] = tuple(c for c in MODEL_CAPABILITIES if c in caps)
    invalidate_use_case_defs(state)
    _sync_projects_from_use_case_defs(state)


def _payload_float(source: dict, key: str, default: float) -> float:
    try:
        value = float(source.get(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _bounded_project_value(field_name: str, value: float) -> float:
    lo, hi = PROJECT_FIELD_BOUNDS[field_name]
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite.")
    return min(max(numeric, lo), hi)


def _infer_project_kind(state: PlannerState, proj: Project) -> str:
    current = getattr(proj, "kind_key", "custom")
    if current == "custom" or _find_use_case_def(state, current) is not None:
        return current
    for preset in get_use_case_defs(state):
        if getattr(proj, "name", "") == preset["name"]:
            return str(preset["key"])
    return "custom"


def normalize_projects(state: PlannerState):
    normalize_use_case_defs(state)
    for proj in state.projects:
        proj.kind_key = _infer_project_kind(state, proj)
        preset = _find_use_case_def(state, proj.kind_key) if proj.kind_key != "custom" else None
        if preset is not None:
            _apply_preset_definition(proj, preset, preserve_scale=True)
        else:
            proj.scale_kind = _normalize_scale_kind({"scale_kind": getattr(proj, "scale_kind", {})})
            if getattr(proj, "scale_value", None) is None:
                proj.scale_value = tokens_to_scale_value(
                    getattr(proj, "tokens_day", 0.0), proj.scale_kind
                )
            else:
                proj.scale_value = max(0.0, float(proj.scale_value))
                proj.tokens_day = scale_value_to_tokens(proj.scale_value, proj.scale_kind)
        if not isinstance(proj.requires, frozenset):
            proj.requires = frozenset(c for c in (proj.requires or ()) if c in ALLOWED_CAPABILITIES)
        if proj.in_pre not in DIST_PRESETS:
            proj.in_pre = "Chat"
        if proj.out_pre not in DIST_PRESETS:
            proj.out_pre = "Chat"
        proj.difficulty = _bounded_project_value("difficulty", getattr(proj, "difficulty", 0.3))
        proj.tokens_day = _bounded_project_value("tokens_day", getattr(proj, "tokens_day", 0.0))
        proj.scale_value = tokens_to_scale_value(proj.tokens_day, getattr(proj, "scale_kind", {}))
        proj.wtp_per_m = _bounded_project_value("wtp_per_m", getattr(proj, "wtp_per_m", 1.0))
        proj.min_success_rate = _bounded_project_value(
            "min_success_rate", getattr(proj, "min_success_rate", 0.85)
        )
        proj.quality_floor = _bounded_project_value(
            "quality_floor", getattr(proj, "quality_floor", 0.0)
        )
        proj.quality_domain = normalize_quality_domain(getattr(proj, "quality_domain", "general"))
        proj.quality_weights = normalize_quality_weights(
            getattr(proj, "quality_weights", None),
            proj.quality_domain,
        )
        proj.quality_domain = max(proj.quality_weights, key=proj.quality_weights.get)
        proj.prefix_hit_rate = min(max(float(getattr(proj, "prefix_hit_rate", 0.0)), 0.0), 1.0)
        proj.latent_jobs_day = _bounded_project_value(
            "latent_jobs_day", getattr(proj, "latent_jobs_day", 0.0)
        )
        proj.unlock_price_per_m = _bounded_project_value(
            "unlock_price_per_m", getattr(proj, "unlock_price_per_m", 0.0)
        )
    _sync_aggregate_distribution(state)


@bumps_revision
def add_gpu(state: PlannerState, gpu_type: str, count: int = 8):
    count = normalize_gpu_count(gpu_type, count)
    existing = next((g for g in state.gpus if g.gpu_type == gpu_type), None)
    if existing:
        existing.count = normalize_gpu_count(gpu_type, existing.count + count)
    else:
        if len(state.gpus) >= MAX_GPU_POOLS:
            raise ValueError(f"A scenario may contain at most {MAX_GPU_POOLS} GPU pools.")
        state.gpus.append(
            GpuPool(
                _next_uid(),
                gpu_type,
                count,
                GPUS[gpu_type].default_tco_per_gpu_hour,
            )
        )


@bumps_revision
def remove_gpu(state: PlannerState, gpu_uid: int):
    state.models = [m for m in state.models if m.gpu_uid != gpu_uid]
    state.gpus = [g for g in state.gpus if g.uid != gpu_uid]


@bumps_revision
def change_gpu_qty(state: PlannerState, gpu_uid: int, delta: int) -> list[ModelAssignment]:
    gp = state.find_gpu(gpu_uid)
    if gp is None:
        return []

    changed = []
    new_count = normalize_gpu_count(gp.gpu_type, gp.count + delta, allow_zero=True)
    used = state.used_gpu_for_pool(gpu_uid)
    if new_count < used:
        excess = used - new_count
        for am in reversed(state.models):
            if am.gpu_uid != gpu_uid or excess <= 0:
                continue
            take = min(am.gpu_count, excess)
            am.gpu_count -= take
            excess -= take
            changed.append(am)

    gp.count = new_count
    if new_count == 0:
        state.models = [m for m in state.models if m.gpu_uid != gpu_uid]
        state.gpus = [g for g in state.gpus if g.uid != gpu_uid]
    return changed


@bumps_revision
def add_model_assignment(
    state: PlannerState,
    model_key: str,
    gpu_uid: int,
    gpu_count: int,
    prec: str,
    *,
    configuration: Model | None = None,
    layout: tuple[int, int, int] = (1, 1, 1),
    auto_selected: bool = False,
) -> ModelAssignment:
    model = configuration or MODELS[model_key]
    tp, pp, dp = layout
    am = ModelAssignment(
        _next_uid(),
        model_key,
        gpu_uid,
        gpu_count,
        tp,
        dp,
        prec,
        pp,
        artifact_id=model.selected_artifact_id,
        execution_backend=model.execution_backend,
        kv_precision=model.cache_precision,
        recurrent_precision=model.recurrent_precision,
        serving_runtime=model.serving_runtime,
        runtime_version=model.runtime_version,
    )
    state.models.append(am)
    if not auto_selected:
        state.auto_mode = False
        state.auto_excluded = []
    return am


@bumps_revision
def auto_exclude_model(state: PlannerState, model_uid: int):
    am = state.find_model(model_uid)
    if am is None:
        return
    model_key = am.model_key
    state.models = [m for m in state.models if m.uid != model_uid]
    if model_key in state.auto_excluded:
        return
    state.auto_excluded.append(model_key)


@bumps_revision
def auto_reallow_model(state: PlannerState, model_key: str):
    if model_key not in state.auto_excluded:
        return
    state.auto_excluded = [k for k in state.auto_excluded if k != model_key]


@bumps_revision
def remove_model(state: PlannerState, model_uid: int):
    state.models = [m for m in state.models if m.uid != model_uid]


@bumps_revision
def set_model_prec(state: PlannerState, model_uid: int, prec: str):
    am = state.find_model(model_uid)
    if am is None:
        return
    am.prec = normalize_precision(prec)
    am.artifact_id = default_artifact_id(MODELS[am.model_key], am.prec)
    return am


@bumps_revision
def set_model_artifact(
    state: PlannerState,
    model_uid: int,
    artifact_id: str,
    execution: str = "auto",
    kv: str = "auto",
    recurrent: str = "auto",
    serving_runtime: str = "generic",
    runtime_version: str = "",
):
    am = state.find_model(model_uid)
    if am is None:
        raise ValueError("Model assignment not found.")
    precision = artifact_precision(MODELS[am.model_key], artifact_id)
    validate_settings(execution, kv, recurrent)
    validate_runtime(serving_runtime, runtime_version)
    am.artifact_id = artifact_id
    am.prec = precision
    am.execution_backend = execution
    am.kv_precision = kv
    am.recurrent_precision = recurrent
    am.serving_runtime = serving_runtime
    am.runtime_version = runtime_version
    return am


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


BATCH_PATTERN = "batch"


@bumps_revision
def set_project_day_shape(state: PlannerState, project_uid: int, value: str):
    """Set when a use case's demand arrives: a day shape, or "batch" (any free hour)."""
    proj = state.find_project(project_uid)
    if proj is None:
        return
    if value == BATCH_PATTERN:
        proj.batch_eligible = True
    elif value in ALLOWED_DAY_SHAPES:
        proj.batch_eligible = False
        proj.day_shape = value


@bumps_revision
def set_project_scale_locked(state: PlannerState, project_uid: int, locked: bool):
    """Lock or unlock a use case's volume without changing the number shown.

    Unlocked volumes are stored at the reference company size; the effective value is
    stored x multiplier. Converting on toggle keeps what the user sees continuous.
    """
    project = next((p for p in state.projects if p.uid == project_uid), None)
    if project is None or bool(locked) == project.scale_locked:
        return
    multiplier = demand_multiplier(state)
    if multiplier <= 0:
        return
    shown = float(project.scale_value or 0.0) * (1.0 if project.scale_locked else multiplier)
    project.scale_locked = bool(locked)
    base = shown if project.scale_locked else shown / multiplier
    project.scale_value = base
    project.tokens_day = scale_value_to_tokens(base, project.scale_kind)


@bumps_revision
def set_model_key(state: PlannerState, model_uid: int, model_key: str, precision: str):
    """Replace the model on an existing assignment, keeping its pool and GPU count.

    Mirrors the simulation behind the "best model swap" recommendation so applying
    a recommendation reproduces what was scored: same pool, same GPUs, the
    recommended precision and that precision's default artifact.
    """
    am = state.find_model(model_uid)
    if am is None:
        raise ValueError("Model assignment not found.")
    model = MODELS.get(model_key)
    if model is None or model.hidden:
        raise ValueError("Invalid model key.")
    precision = normalize_precision(precision)
    am.model_key = model_key
    am.prec = precision
    am.artifact_id = default_artifact_id(model, precision)
    normalize_assignment_spec(am)
    return am


@bumps_revision
def set_model_spec(state: PlannerState, model_uid: int, method: str, spec_k: int):
    am = state.find_model(model_uid)
    if am is None:
        return
    method = str(method or "off")
    selected_profile = None
    if method != "off":
        model = MODELS.get(am.model_key)
        if model is None:
            method = "off"
        profiles = getattr(model, "speculative_profiles", ()) or ()
        profile_methods = {getattr(p, "method", "") for p in profiles}
        if method == "ngram":
            # ngram needs no draft weights: available on any plain text model.
            if model.is_asr_model or model.is_embedding_model or model.is_decision_model:
                method = "off"
        elif method not in profile_methods:
            method = "off"
        else:
            selected_profile = next(
                (p for p in profiles if getattr(p, "method", "") == method), None
            )
    try:
        spec_k = int(spec_k)
    except (TypeError, ValueError):
        spec_k = 0
    supported_ks = tuple(getattr(selected_profile, "supported_ks", ()) or ())
    if spec_k > 0 and supported_ks and spec_k not in supported_ks:
        # Invalid manual depths are rejected instead of being silently snapped
        # to a nearby calibrated k. The UI only offers supported values.
        return
    am.spec_method = method
    am.spec_k = min(max(spec_k, 0), 32) if method != "off" else 0
    if method != "off" and am.gpu_count > 0:
        gp = state.find_gpu(am.gpu_uid)
        # Account for the selected checkpoint, including BF16 expansion and
        # execution support, before reserving any additional drafter weights.
        model = am.model
        candidate = resolve_spec_runtime(
            model, am.spec_method, am.spec_k, state.spec_acceptance, am.prec
        )
        if (
            gp is None
            or candidate is None
            or not valid_strategies(
                model,
                am.gpu_count,
                gp.gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                candidate,
            )
        ):
            # Do not let a drafter selection silently make the deployment
            # disappear. Keep the known-good target-only assignment instead.
            am.spec_method = "off"
            am.spec_k = 0
    return am


@bumps_revision
def set_model_gpu_count(state: PlannerState, model_uid: int, count: int):
    am = state.find_model(model_uid)
    if am is None:
        return
    gp = state.find_gpu(am.gpu_uid)
    if gp is None:
        am.gpu_count = 0
        return
    others_used = sum(
        x.gpu_count for x in state.models if x.uid != am.uid and x.gpu_uid == am.gpu_uid
    )
    max_avail = max(0, gp.count - others_used)
    am.gpu_count = min(count, max_avail)
    return am


@bumps_revision
def set_model_strat(
    state: PlannerState, model_uid: int, tp: int, pp: int, dp: int, phase: str = "decode"
):
    am = state.find_model(model_uid)
    if am is None:
        return

    # Validate the strategy before setting
    if am.gpu_count <= 0:
        return

    gp = state.find_gpu(am.gpu_uid)
    if gp is None:
        return

    model = am.model
    spec = resolve_spec_runtime(model, am.spec_method, am.spec_k, state.spec_acceptance, am.prec)
    valid = valid_strategies(
        model,
        am.gpu_count,
        gp.gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        spec,
    )

    strategy = (tp, pp, dp)
    if strategy not in valid:
        # Optionally could set to default or keep current
        return

    # Old clients send a single phase. Both phases share the same resident
    # copy, so changing only one would make the deployment disappear.
    if phase in ("prefill", "decode", "both"):
        am.prefill_tp, am.prefill_pp, am.prefill_dp = strategy
        am.tp, am.pp, am.dp = strategy


@bumps_revision
def set_model_gpu_pool(state: PlannerState, model_uid: int, gpu_uid: int):
    am = state.find_model(model_uid)
    if am is None:
        return
    am.gpu_uid = gpu_uid
    others_used = sum(x.gpu_count for x in state.models if x.uid != am.uid and x.gpu_uid == gpu_uid)
    gp = state.find_gpu(gpu_uid)
    max_avail = gp.count - others_used if gp else 0
    am.gpu_count = min(am.gpu_count, max_avail)
    return am


@bumps_revision
def set_dist_preset(state: PlannerState, kind: str, preset_key: str):
    if kind == "embedding_doc":
        preset = EMBEDDING_DOC_PRESETS.get(preset_key)
        if not preset:
            return
        state.embedding_doc_dist = list(preset)
        state.embedding_doc_pre = preset_key
        state.task_il = avg_dist(state.embedding_doc_dist, EMBEDDING_DOC_BUCKETS)
        state.task_ol = 0
        return

    preset = DIST_PRESETS.get(preset_key)
    if not preset:
        return
    if kind == "in":
        state.in_dist = list(preset["in"])
        state.in_pre = preset_key
    else:
        state.out_dist = list(preset["out"])
        state.out_pre = preset_key


@bumps_revision
def set_dist_value(state: PlannerState, kind: str, index: int, value: int):
    value = min(max(int(value), 0), 1_000_000)
    if kind == "embedding_doc":
        if 0 <= index < len(state.embedding_doc_dist):
            state.embedding_doc_dist[index] = value
        state.embedding_doc_pre = ""
        state.task_il = avg_dist(state.embedding_doc_dist, EMBEDDING_DOC_BUCKETS)
        state.task_ol = 0
    elif kind == "in":
        if 0 <= index < len(state.in_dist):
            state.in_dist[index] = value
        state.in_pre = ""
    else:
        if 0 <= index < len(state.out_dist):
            state.out_dist[index] = value
        state.out_pre = ""


@bumps_revision
def set_spec_acceptance(state: PlannerState, value: float):
    state.spec_acceptance = min(max(value, 0.0), 0.99)


@bumps_revision
def set_projection_choice(state: PlannerState, key: str, value: str):
    if key == "projection_day_shape":
        state.projection_day_shape = normalize_day_shape(value)
    elif key == "corpo_cloud":
        state.corpo_cloud = normalize_corpo_cloud(value)


@bumps_revision
def set_projection_toggle(state: PlannerState, key: str, value: bool):
    if key == "projection_include_latent":
        state.projection_include_latent = bool(value)


@bumps_revision
def set_gpu_machines(state: PlannerState, gpu_uid: int, gpus_per_machine: int, network_gbps: float):
    gp = state.find_gpu(gpu_uid)
    if gp is None:
        return
    gp.gpus_per_machine = max(0, min(int(gpus_per_machine), 1024))
    gp.network_gbps_per_gpu = max(0.0, min(float(network_gbps), 3200.0))


@bumps_revision
def set_gpu_cost(state: PlannerState, gpu_uid: int, cost: float):
    gp = state.find_gpu(gpu_uid)
    if gp is None:
        return
    gp.cost_per_gpu_hour = max(0.0, cost)
