"""Spark allocation previews share the User Pareto curve and speed-floor search."""

from dataclasses import replace

from data.deepseek_spark import SPARK_RECIPES
from deployment import ResolvedAssignment
from domain.assignments import GpuPool, ModelAssignment
from domain.configuration import PlannerState
from engine.inference.memory import spark_required_bytes
from engine.placement.addition import spark_budget_hint
from engine.placement.allocations import Load, compare_allocations, evaluate_option, with_layout
from engine.placement.feasibility import probe_batch_sizes
from presentation.series.generation import _decode_evaluator, _target_capacity


def measure_load(state: PlannerState, am: ResolvedAssignment, target: float) -> Load | None:
    _, evaluate = _decode_evaluator(state, am, am.model, check_workload=True)
    if not evaluate:
        return None
    single = evaluate(1)[0]
    if not single:
        return None
    # Match the planner's geometric probes, also checking the exact last
    # available slot when memory or stream count cuts a batch short.
    limit = min(128, single.max_slots)
    batches = {b for b in probe_batch_sizes(am.dp) if b <= limit} | {1, limit}
    peak, batch = max((r.tps, b) for b in batches if (r := evaluate(b)[0]))
    # Keep peak decode separate from the repeated-request speed floor.
    _, sustained = _decode_evaluator(state, am, am.model, check_workload=True, sustained=True)
    users = _target_capacity(sustained, target) if sustained else 0
    return Load(users, peak, batch, single.per_user_tps)


def recipe_rows(
    state: PlannerState, pool: GpuPool, am: ModelAssignment, target: float
) -> list[dict]:
    rows = []
    for (key, pin), recipe in SPARK_RECIPES.items():
        if key != am.model_key:
            continue
        variant = replace(am, artifact_id=pin, prec=recipe.profile.precision_key)
        # Compare equally sized replicas alongside each minimum deployment.
        copies = {1}
        if recipe.tp == 2 and pool.count >= 4:
            copies.add(2)
        for dp in sorted(copies):
            candidate = with_layout(variant, recipe.tp, 1, dp)
            option, issue = evaluate_option(state, pool.gpu, candidate, target, measure_load)
            if candidate.gpu_count > pool.count:
                option, issue = None, f"Needs {candidate.gpu_count} Sparks."
            elif not option and (hint := spark_budget_hint(state, am.model, pin)):
                issue = f"Needs a {hint.percent}% cap. {issue}"
            rows.append(
                dict(
                    recipe=recipe,
                    pin=pin,
                    count=candidate.gpu_count,
                    copies=dp,
                    option=option,
                    issue=issue,
                    required=spark_required_bytes(recipe, state.profiled_non_kv_gb),
                )
            )
    return sorted(rows, key=lambda row: row["count"])


def deployment_options(
    state: PlannerState,
    pool: GpuPool,
    objective: str = "interactive",
    target: float = 10,
    demand: dict[int, int] | None = None,
    artifacts: dict[int, str] | None = None,
) -> dict:
    result = compare_allocations(
        state, pool, objective, target, demand or {}, artifacts or {}, measure_load
    )
    result["recipes"] = {am.uid: recipe_rows(state, pool, am, target) for am in result["choices"]}
    return result
