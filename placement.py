"""Public imports retained for existing planner integrations."""

from engine.placement.addition import ModelAddPlan as ModelAddPlan
from engine.placement.addition import _automatic_formats as _automatic_formats
from engine.placement.addition import no_fit_reason as no_fit_reason
from engine.placement.addition import plan_model_add as plan_model_add
from engine.placement.eligibility import _active_project_demand as _active_project_demand
from engine.placement.eligibility import model_serves_project as _model_serves_project
from engine.placement.expansion import apply_gpu_expansion as apply_gpu_expansion
from engine.placement.feasibility import FitIssue as FitIssue
from engine.placement.feasibility import Layout as Layout
from engine.placement.feasibility import _sample_performance as _sample_performance
from engine.placement.feasibility import prefill_probe as prefill_probe
from engine.placement.feasibility import probe_batch_sizes as _probe_batch_sizes
from engine.placement.feasibility import workload_issue as workload_issue
from engine.placement.formats import _replica_counts as _replica_counts
from engine.placement.formats import auto_configured_model as auto_configured_model
from engine.placement.formats import best_precision_need as _best_precision_need
from engine.placement.formats import gpu_count_options as _gpu_count_options
from engine.placement.formats import min_gpu_count_for_pool as _min_gpu_count_for_pool
from engine.placement.resolution import _assignment_memories as _assignment_memories
from engine.placement.resolution import assignment_issue as assignment_issue
from engine.placement.resolution import get_deployed as get_deployed
from engine.placement.resolution import resolve_deployment as resolve_deployment
from engine.placement.selection import _auto_assignment_demand as _auto_assignment_demand
from engine.placement.selection import _auto_assignment_growth_key as _auto_assignment_growth_key
from engine.placement.selection import _auto_candidate_key as _auto_candidate_key
from engine.placement.selection import _auto_covered_demand as _auto_covered_demand
from engine.placement.selection import _auto_model_kv_size as _auto_model_kv_size
from engine.placement.selection import _auto_model_value as _auto_model_value
from engine.placement.selection import _auto_model_work_size as _auto_model_work_size
from engine.placement.selection import _auto_portfolio_quality as _auto_portfolio_quality
from engine.placement.selection import _auto_quality_margin as _auto_quality_margin
from engine.placement.selection import (
    _auto_required_capability_count as _auto_required_capability_count,
)
from engine.placement.selection import _auto_served_projects as _auto_served_projects
from engine.placement.selection import _auto_weighted_success as _auto_weighted_success
from engine.placement.selection import _grow_auto_assignments as _grow_auto_assignments
from engine.placement.selection import _seed_empty_auto_pools as _seed_empty_auto_pools
from engine.placement.selection import auto_select_models as auto_select_models
from engine.placement.strategies import _choose_strategy as _choose_strategy
from engine.placement.strategies import preferred_strategy as _preferred_strategy
from engine.placement.strategies import retune_model as _retune_model
from engine.placement.strategies import retune_models as retune_models

__all__ = [
    "FitIssue",
    "Layout",
    "ModelAddPlan",
    "_active_project_demand",
    "_assignment_memories",
    "_auto_assignment_demand",
    "_auto_assignment_growth_key",
    "_auto_candidate_key",
    "_auto_covered_demand",
    "_auto_model_kv_size",
    "_auto_model_value",
    "_auto_model_work_size",
    "_auto_portfolio_quality",
    "_auto_quality_margin",
    "_auto_required_capability_count",
    "_auto_served_projects",
    "_auto_weighted_success",
    "_automatic_formats",
    "_best_precision_need",
    "_choose_strategy",
    "_gpu_count_options",
    "_grow_auto_assignments",
    "_min_gpu_count_for_pool",
    "_model_serves_project",
    "_preferred_strategy",
    "_probe_batch_sizes",
    "_replica_counts",
    "_retune_model",
    "_sample_performance",
    "_seed_empty_auto_pools",
    "apply_gpu_expansion",
    "assignment_issue",
    "auto_configured_model",
    "auto_select_models",
    "get_deployed",
    "no_fit_reason",
    "plan_model_add",
    "prefill_probe",
    "resolve_deployment",
    "retune_models",
    "workload_issue",
]
