"""Domain configuration."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from data import (
    CORPO_CLOUD_DEFAULT,
    DIST_PRESETS,
    EMBEDDING_DOC_BUCKETS,
    EMBEDDING_DOC_PRESETS,
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
    PROJECT_PRESETS,
)
from domain.assignments import GpuPool, ModelAssignment, normalize_assignment_spec
from domain.distributions import avg_dist
from domain.efficiency import EfficiencyParams
from domain.project import Project
from domain.settings import (
    DEFAULT_AUTO_MODEL_STRATEGY,
    DEFAULT_DAY_SHAPE,
    DEFAULT_PLOT_MODE,
    normalize_auto_strategy,
    normalize_corpo_cloud,
    normalize_day_shape,
    normalize_plot_mode,
)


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
    shortcut_overlap: float = 0.0
    expert_reuse: float = 0.95
    link_eff: float = 0.65  # Zero restores legacy HBM coupling and flat link costs.
    pd_interference: float = 0.50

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
    _scenario_fingerprint_cache: Optional[tuple[int, str]] = field(
        default=None, init=False, repr=False, compare=False
    )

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
            shortcut_overlap=self.shortcut_overlap,
            expert_reuse=self.expert_reuse,
            link_eff=self.link_eff,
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
            shortcut_overlap=self.shortcut_overlap,
            expert_reuse=self.expert_reuse,
            link_eff=self.link_eff,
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


DEFAULT_SCENARIO_PATH = Path(__file__).resolve().parents[1] / "default_scenario.json"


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
