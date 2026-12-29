"""Compare complete allocations on a pool of independent, one-GPU Sparks.

The user chooses the weights. Search never trades quality for capacity implicitly.
Non-generation assignments stay on their original hardware and layout.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256

from data import GPU
from data.deepseek_spark import SPARK_RECIPES
from data.use_case_modalities import model_workload_kind
from deployment import ResolvedAssignment
from domain.assignments import GpuPool, ModelAssignment
from domain.configuration import PlannerState
from engine.inference.execution import resolve_execution
from engine.inference.runtime import required_spec_runtime, spec_runtime_for
from engine.inference.strategies import valid_strategies
from engine.placement.feasibility import prefill_probe
from engine.placement.resolution import assignment_issue, evaluate_deployment

OBJECTIVES = {
    "interactive": "Interactive",
    "throughput": "Peak throughput",
    "efficiency": "Fewest Sparks",
    "redundancy": "Redundancy",
}


@dataclass(frozen=True)
class Load:
    users: int
    peak: int
    peak_batch: int
    single: float


Measure = Callable[[PlannerState, ResolvedAssignment, float], Load | None]


@dataclass(frozen=True)
class Option:
    assignment: ModelAssignment
    load: Load
    remaining: int
    first_token: float
    weights: float
    runtime: float
    cache: float
    fabric: str

    def capacity(self, objective: str) -> int:
        return self.remaining if objective == "redundancy" else self.load.users

    def score(self, objective: str, demand: int) -> tuple:
        if objective == "throughput":
            return (self.load.peak, self.load.users, self.load.single)
        capacity = self.capacity(objective)
        return (capacity >= demand, capacity, self.load.users, self.load.peak)


@dataclass(frozen=True)
class Plan:
    options: tuple[Option, ...]
    used: int
    met: int
    users: int
    peak: int

    def score(self, objective: str) -> tuple:
        if objective == "throughput":
            return self.peak, -self.used, self.users
        if objective == "efficiency":
            return self.met, -self.used, self.users, self.peak
        return self.met, self.users, -self.used, self.peak

    @property
    def key(self) -> str:
        # A stale preview must never apply a different split or artifact by index.
        return sha256(repr(self.options).encode()).hexdigest()[:24]


def selected_models(state: PlannerState, pool: GpuPool) -> list[ModelAssignment]:
    # Include staged LLMs at zero: the user may be trying to free their first GPU.
    return [
        a for a in state.models if a.gpu_uid == pool.uid and model_workload_kind(a.model) == "llm"
    ]


def with_layout(am: ModelAssignment, tp: int, pp: int, dp: int) -> ModelAssignment:
    return replace(
        am, gpu_count=tp * pp * dp, tp=tp, pp=pp, dp=dp, prefill_tp=tp, prefill_pp=pp, prefill_dp=dp
    )


def evaluate_option(
    state: PlannerState, gpu: GPU, am: ModelAssignment, target: float, measure: Measure
) -> tuple[Option | None, str]:
    evaluation = evaluate_deployment(state, am, gpu)
    if issue := assignment_issue(state, am, evaluation):
        return None, issue.detail
    mem = evaluation.decode_memory
    resolved = ResolvedAssignment(am, gpu, "decode", evaluation.prefill_memory, mem)
    load = measure(state, resolved, target)
    model = am.model
    prompt = prefill_probe(
        state, model, gpu, am.prec, resolved.layout, spec_runtime_for(state, am, model)
    )
    if not mem or not load or not prompt:
        return None, "No capacity at this workload."
    remaining = 0
    if am.dp > 1:
        # Each copy owns disjoint machines. Losing one Spark removes that entire
        # replica. Re-evaluate the surviving group, including Auto depth choices.
        survivor = with_layout(am, am.tp, am.pp, am.dp - 1)
        after = measure(state, replace(resolved, assignment=survivor), target)
        remaining = after.users if after else 0
    return Option(
        am,
        load,
        remaining,
        prompt.service_time,
        mem.budgeted_weights,
        mem.profiled_non_kv,
        mem.kv_reserved,
        gpu.fabric_label(am.tp * am.pp),
    ), ""


def _explain(state: PlannerState, gpu: GPU, am: ModelAssignment, count: int) -> str:
    if count <= 0:
        return "No Sparks available after reserving other workloads."
    model = am.model
    execution = resolve_execution(gpu, model, am.prec)
    if execution.status == "unsupported":
        return execution.note
    if recipe := model.spark_recipe:
        if count % recipe.tp:
            return f"Needs a multiple of {recipe.tp} Sparks."
        candidate = with_layout(am, recipe.tp, 1, count // recipe.tp)
    elif gpu.spark_fabric == "pairs" and count > 2:
        return "No layout fits within independent pairs."
    else:
        candidate = with_layout(am, count, 1, 1)
    if issue := assignment_issue(state, candidate):
        return issue.detail
    return "No compatible layout fits the memory and link limits."


def choices_for(
    state: PlannerState,
    pool: GpuPool,
    am: ModelAssignment,
    limit: int,
    objective: str,
    target: float,
    demand: int,
    measure: Measure,
) -> tuple[list[Option], str]:
    gpu, model = pool.gpu, am.model
    spec = required_spec_runtime(state, am, model, am.prec)
    options = []
    reason = ""
    for count in range(1, limit + 1):
        best: Option | None = None
        for layout in valid_strategies(
            model, count, gpu, state.mu, state.profiled_non_kv_gb, am.prec, spec
        ):
            option, issue = evaluate_option(state, gpu, with_layout(am, *layout), target, measure)
            if option and (
                not best or option.score(objective, demand) > best.score(objective, demand)
            ):
                best = option
            if issue:
                reason = issue
        if best:
            options.append(best)
    if not options and not reason:
        reason = _explain(state, gpu, am, limit)
    return options, reason


def _combine(
    groups: list[list[Option]], available: int, objective: str, demand: list[int]
) -> list[Plan]:
    """Bounded k-best knapsack. For a fixed number of Sparks all future
    assignments have identical resources. Scores are additive, so keeping the
    top k prefixes at each cost preserves the global top k, including idle GPUs.
    """
    keep = 16
    front = {0: [Plan((), 0, 0, 0, 0)]}
    for group, floor in zip(groups, demand):
        next_front: dict[int, list[Plan]] = {}
        for used, prefixes in front.items():
            for opt in group:
                cost = used + opt.assignment.gpu_count
                if cost > available:
                    continue
                users = opt.capacity(objective)
                candidates = next_front.setdefault(cost, [])
                candidates.extend(
                    Plan(
                        p.options + (opt,),
                        cost,
                        p.met + int(users >= floor),
                        p.users + users,
                        p.peak + opt.load.peak,
                    )
                    for p in prefixes
                )
        for _cost, plans in next_front.items():
            plans.sort(key=lambda plan: plan.score(objective), reverse=True)
            del plans[keep:]
        front = next_front
    return sorted(
        (p for group in front.values() for p in group),
        key=lambda p: p.score(objective),
        reverse=True,
    )[:keep]


def compare_allocations(
    state: PlannerState,
    pool: GpuPool,
    objective: str,
    target: float,
    demand: dict[int, int],
    artifacts: dict[int, str],
    measure: Measure,
) -> dict:
    if pool.gpu_type != "DGX_SPARK" or objective not in OBJECTIVES:
        raise ValueError("Invalid deployment comparison.")
    models = selected_models(state, pool)
    if not models:
        raise ValueError("Select a text generation model first.")
    pinned = [a for a in state.models if a.gpu_uid == pool.uid and a.gpu_count and a not in models]
    available = pool.count - sum(a.gpu_count for a in pinned)
    floors = [demand.get(am.uid, 1) for am in models]
    base: dict = dict(
        limit_notice="",
        excluded=[],
        models=models,
        available=available,
        plans=[],
        best=None,
        reasons=[],
        pinned=pinned,
        current=[],
        choices=[],
        objective=objective,
        target=target,
        floors=floors,
    )
    reasons: list[str] = base["reasons"]
    for am in pinned:
        if blocked := assignment_issue(state, am):
            reasons.append(f"{am.model.name} · {blocked.detail}")
    # Exhaustive per-layout evaluation includes a full chart floor search. Bound
    # synchronous work on unusually large imported pools, never sample silently.
    if available > 64 or len(models) * available > 256:
        base["limit_notice"] = (
            "Interactive search supports up to 64 available Sparks and 256 model × Spark combinations."
        )
        return base
    groups: list[list[Option]] = []
    for am, floor in zip(models, floors):
        chosen = artifacts.get(am.uid, am.artifact_id)
        candidate = am
        if chosen != am.artifact_id:
            recipe = SPARK_RECIPES.get((am.model_key, chosen))
            if not recipe:
                raise ValueError("Unknown Spark deployment for this model.")
            candidate = replace(am, artifact_id=chosen, prec=recipe.profile.precision_key)
        base["choices"].append(candidate)
        current, issue = evaluate_option(state, pool.gpu, am, target, measure)
        base["current"].append((current, issue))
        group, reason = choices_for(
            state, pool, candidate, available, objective, target, floor, measure
        )
        if not group:
            reasons.append(f"{am.model.name} · {reason}")
        groups.append(group)
    if len(groups) == 2 and available <= 16:
        # Explain the missing fully occupied splits in the same model order.
        feasible = [{o.assignment.gpu_count for o in group} for group in groups]
        for n in range(1, available):
            split = (n, available - n)
            for i, count in enumerate(split):
                if count not in feasible[i]:
                    am = base["choices"][i]
                    reason = _explain(state, pool.gpu, am, count)
                    base["excluded"].append((n, available - n, am.model.name, reason))
                    break
    if reasons:
        return base
    minimum = sum(group[0].assignment.gpu_count for group in groups)
    if minimum > available:
        counts = " + ".join(str(group[0].assignment.gpu_count) for group in groups)
        reasons.append(
            f"Minimum split {counts} needs {minimum} Sparks. Only {available} available."
        )
        return base
    plans = _combine(groups, available, objective, floors)
    base["plans"] = plans
    if plans and (objective == "throughput" or plans[0].met == len(models)):
        base["best"] = plans[0]
    return base


def apply_allocation(state: PlannerState, plan: Plan) -> None:
    # Called only with a fresh server-side result under the request scope lock.
    replacements = {opt.assignment.uid: opt.assignment for opt in plan.options}
    state.models = [replacements.get(am.uid, am) for am in state.models]
    state.auto_mode = False
    state.auto_excluded = []
