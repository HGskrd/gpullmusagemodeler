"""Constrained alternatives for a single workload portfolio. No session mutations."""

from __future__ import annotations

import copy
from dataclasses import asdict
from statistics import mean

import cloud_policy
from data import GPUS, MODELS
from data.hardware import GPU_TCO_COMPLETE_SYSTEMS, GPU_TCO_POWER_WATTS_OVERRIDE, GPU_TCO_PRICE_USD
from data.hardware_picker import purchasable_gpu_keys
from data.specs import PRECISIONS
from domain.hardware import add_gpu, set_model_prec
from engine.evidence import digest, number
from engine.market.pricing import current_cloud_pricing_revision
from engine.placement.eligibility import model_serves_project
from engine.placement.expansion import apply_gpu_expansion
from engine.placement.selection import auto_select_models
from engine.placement.strategies import retune_models
from engine.study_cache import StudyResources
from engine.workloads import WorkloadStudy

GOALS = {
    "coverage": "Maximum local coverage",
    "cost": "Minimum daily cost",
    "quality": "Highest LLM quality",
    "latency": "Lowest LLM response time",
    "local": "Least cloud use",
    "energy": "Minimum energy",
    "existing": "Existing fleet only",
}
LIMITS = {
    "util": (0.8, 0.01, 1),
    "ttft": (0, 0, 1e7),
    "speed": (0, 0, 1e6),
    "budget": (0, 0, 1e10),
    "coverage": (0, 0, 1),
    "growth": (1, 0.01, 100),
    "burst": (3, 1, 6),
    "wait": (1, 0, 600),
    "shift": (0, -1, 1),
    "life": (4, 1, 30),
    "residual": (0.1, 0, 1),
    "finance": (0.05, 0, 1),
    "support": (0.03, 0, 1),
    "electricity": (0.15, 0, 100),
    "pue": (1.3, 1, 5),
    "idle": (0.2, 0, 1),
    "hosts": (0, 0, 1e10),
    "spares": (0, 0, 5),
    "api_factor": (1, 0.01, 100),
    "count": (8, 1, 1024),
    "rent": (0, 0, 1e6),
}


def options(raw: dict, state) -> dict:
    opt: dict = {k: number(raw.get(k, v), k, lo, hi) for k, (v, lo, hi) in LIMITS.items()}
    for k in ("search", "owned", "simulate", "sensitivity", "offline"):
        if raw.get(k, False) not in (True, False, "on"):
            raise ValueError(f"Invalid {k} switch.")
        opt[k] = bool(raw.get(k))
    goal = raw.get("goal", "coverage")
    if not isinstance(goal, str) or goal not in GOALS:
        raise ValueError("Choose a planning objective.")
    opt["goal"] = goal
    gpu = raw.get("gpu", "")
    if not isinstance(gpu, str) or (gpu and gpu not in purchasable_gpu_keys()):
        raise ValueError("Choose a listed accelerator.")
    opt["gpu"] = gpu
    if not opt["count"].is_integer():
        raise ValueError("Choose a whole number of GPUs.")
    if len(state.projects) * max(len(state.models), 1) > 1000:
        raise ValueError(
            "Split this study into smaller portfolios (up to 1,000 project/model pairs)."
        )
    for k in ("records", "chain"):
        opt[k] = raw.get(k, [])
        if not isinstance(opt[k], list):
            raise ValueError(f"{k} needs a JSON array.")
    if len(opt["records"]) > 2000:
        raise ValueError("Maximum 2,000 measurements.")
    if len(opt["chain"]) > 32:
        raise ValueError("Use at most 32 pipeline stages.")
    ids = {p.uid for p in state.projects}
    seen: set[int] = set()
    for stage in opt["chain"]:
        if (
            not isinstance(stage, dict)
            or type(stage.get("uid")) is not int
            or stage["uid"] not in ids - seen
        ):
            raise ValueError("Use each active project ID at most once in the pipeline.")
        seen.add(stage["uid"])
        stage["ratio"] = number(stage.get("ratio", 1), "Conversion ratio", 0, 1e6)
    for k in ("quality", "quotes"):
        source = raw.get(k, {})
        if not isinstance(source, dict):
            raise ValueError(f"{k} needs a JSON object.")
        for key in source:
            if k == "quotes" and key not in GPUS:
                raise ValueError("Unknown hardware quote key.")
            if k == "quality":
                uid, _, model = key.partition("/")
                if uid not in {str(i) for i in ids} or model not in MODELS:
                    raise ValueError("Use project ID/model key for quality.")
        opt[k] = {key: number(v, k, 0, 1 if k == "quality" else 1e10) for key, v in source.items()}
    return opt


def ownership(state, busy: dict, o: dict) -> dict:
    capex = o["hosts"]
    known = power = True
    energy = 0.0
    idle_energy = 0.0
    for pool in state.gpus:
        price = o["quotes"].get(pool.gpu_type, GPU_TCO_PRICE_USD.get(pool.gpu_type, 0))
        known = known and price > 0
        capex += pool.count * price
        watts = GPU_TCO_POWER_WATTS_OVERRIDE.get(pool.gpu_type, pool.gpu.tdp_watts)
        power = power and watts > 0
        active = sum(
            am.gpu_count * busy.get(am.uid, 0) * o["util"]
            for am in state.models
            if am.gpu_uid == pool.uid
        )
        idle_energy += 24 * watts / 1000 * o["pue"] * o["idle"] * pool.count * (1 + o["spares"])
        energy += (
            24
            * watts
            / 1000
            * o["pue"]
            * (o["idle"] * pool.count * (1 + o["spares"]) + (1 - o["idle"]) * active)
        )
    capex *= 1 + o["spares"]
    running = capex * (o["support"] + o["finance"]) / 365 + energy * o["electricity"]
    owned = running + capex * (1 - o["residual"]) / (365 * o["life"])
    rented = sum(pool.count * 24 * pool.cost_per_gpu_hour for pool in state.gpus)
    complete = all(pool.cost_per_gpu_hour > 0 for pool in state.gpus)
    if o["owned"]:
        local = owned if known and power else None
    else:
        local = rented if complete else None
    return dict(
        idle_daily=owned - (energy - idle_energy) * o["electricity"] if known and power else None,
        local=local,
        capex=capex if known else None,
        kwh=energy if power else None,
        owned=owned if known and power else None,
        running=running if known and power else None,
        rental=o["rent"] * 24 * sum(pool.count for pool in state.gpus) if o["rent"] else None,
    )


def evaluate(state, o: dict, cache: dict) -> dict:
    rows, busy, points, trace = WorkloadStudy(state, o, cache).run()
    cost = ownership(state, busy, o)

    def total(k):
        return sum(r.get(k, 0) for r in rows)

    llm = total("llm")
    active = [r for r in rows if r["demand"] > 0]
    coverage = mean(r["served"] / r["demand"] for r in active) if active else 0
    cloud = mean(r["cloud"] / r["demand"] for r in active) if active else 0
    local = cost["local"]
    avoided = total("avoided") * o["api_factor"]
    api = total("api") * o["api_factor"]
    payback = None
    if cost["running"] is not None and avoided > cost["running"] and not total("unpriced"):
        payback = cost["capex"] / (avoided - cost["running"])
    # Linear break-even is meaningful only within the observed load envelope.
    break_even = None
    if (
        cost["owned"] is not None
        and avoided >= cost["owned"]
        and avoided > 0
        and not total("unpriced")
    ):
        contribution = avoided - (cost["owned"] - cost["idle_daily"])
        if contribution > 0:
            break_even = cost["idle_daily"] / contribution
    attempted = sum(pt["requests"] for pt in points)
    measured = sum(pt["requests"] for pt in points if pt["fit"] and pt["fit"]["n"] >= 3)
    return dict(
        calibrated=measured / attempted if attempted else None,
        matched=sum(pt["fit"]["n"] + pt["fit"]["holdouts"] for pt in points if pt["fit"]),
        savings=avoided - local if local is not None and not total("unpriced") else None,
        **cost,
        rows=rows,
        probes=points,
        trace=trace,
        coverage=coverage,
        cloud=cloud,
        quality=total("quality") / llm if llm else None,
        latency=total("latency") / llm if llm else None,
        business=total("business"),
        opportunity=total("opportunity"),
        api=api,
        avoided=avoided,
        partial=bool(total("unpriced")),
        payback=payback,
        break_even=break_even,
        cost=local + api if local is not None else None,
        allocation=[
            dict(**asdict(am), hardware=state.find_gpu(am.gpu_uid).gpu_type) for am in state.models
        ],
        fleet=[asdict(pool) for pool in state.gpus],
    )


def candidates(state, o):
    yield "Current", state
    if not o["search"]:
        return
    seeds = [("Current fleet", state)]
    if o["goal"] != "existing" and o["gpu"]:
        alt = copy.deepcopy(state)
        alt.models = []
        alt.gpus = []
        add_gpu(alt, o["gpu"], int(o["count"]))
        seeds.append((o["gpu"], alt))
        if state.models and sum(m.gpu_count for m in state.models) <= alt.gpus[0].count:
            fixed = copy.deepcopy(alt)
            fixed.models = copy.deepcopy(state.models)
            for am in fixed.models:
                am.gpu_uid = fixed.gpus[0].uid
            if len(fixed.models) == 1:
                fixed.models[0].gpu_count = fixed.gpus[0].count
            retune_models(fixed, preserve_existing=False)
            yield f"{o['gpu']} · preserve models", fixed
    for label, seed in seeds:
        if not seed.gpus:
            continue
        for strategy in ("balanced", "quality", "coverage"):
            alt = copy.deepcopy(seed)
            auto_select_models(alt, strategy)
            yield f"{label} · {strategy}", alt
    if state.models:
        for precision in PRECISIONS:
            alt = copy.deepcopy(state)
            changed = False
            for am in alt.models:
                if (
                    am.prec != precision
                    and am.execution_backend in ("auto", "legacy")
                    and am.model_key in MODELS
                    and not (
                        am.model.is_decision_model
                        or am.model.is_embedding_model
                        or am.model.is_asr_model
                    )
                ):
                    set_model_prec(alt, am.uid, precision)
                    changed = True
            if changed:
                retune_models(alt, preserve_existing=False)
                yield f"Retune · {precision}", alt
        tuned = copy.deepcopy(state)
        retune_models(tuned, preserve_existing=False)
        yield "Retune parallelism", tuned
    if o["goal"] != "existing":
        for am in state.models[:4]:
            alt = copy.deepcopy(state)
            try:
                apply_gpu_expansion(alt, am.uid)
            except ValueError:
                continue
            yield f"Expand {am.model_key} · slot {state.models.index(am) + 1}", alt


def pricing_key():
    return (
        current_cloud_pricing_revision(),
        digest([cloud_policy.effective_catalog(), cloud_policy.corpo_presets()]),
    )


def screened_candidates(state, o, first_pair):
    """Shortlist by compatible projects, never by a blended context proxy.

    Only impossible or duplicate plans are dropped from the final search.
    The preliminary pair gets the same complete bucket evaluation as the
    final comparison. It is not a prediction of which plan will win.
    """
    challenger = None
    best = (-1, 0)
    seen = set()
    for label, alt in candidates(state, o):
        sig = digest(
            [
                [(g.gpu_type, g.count, g.cost_per_gpu_hour) for g in alt.gpus],
                [dict(asdict(a), uid=0) for a in alt.models],
            ]
        )
        if sig in seen:
            continue
        seen.add(sig)
        if label == "Current" or o["quality"] or o["shift"]:
            yield label, alt
            continue
        models = [a.model for a in alt.models if a.gpu_count > 0]
        matches = (any(model_serves_project(m, p) for m in models) for p in alt.projects)
        if not first_pair:
            if any(matches):
                yield label, alt
            continue
        count = sum(matches)
        # Prefer fewer separate deployments for a faster first comparison.
        score = (count, -len(models))
        if count and score > best:
            challenger = (label, alt)
            best = score
    if challenger is not None:
        yield challenger


def report(
    state, raw: dict, *, resources: StudyResources | None = None, first_pair: bool = False
) -> dict:
    o = options(raw, state)
    state = copy.deepcopy(state)
    if o["offline"]:
        state.cloud_enabled = False
    if not state.projects:
        raise ValueError("Add a workload first.")
    cache: dict = dict(resources=resources or StudyResources(), pricing=pricing_key(), phases={})
    plans = []
    base: dict = {}
    for label, alt in screened_candidates(state, o, first_pair):
        result = evaluate(alt, o, cache)
        if label == "Current":
            base = result
        elif not result["allocation"] or not result["coverage"]:
            continue
        losses = [
            a["name"]
            for a, b in zip(base["rows"], result["rows"])
            if a["served"] > b["served"] + max(1e-6, a["served"] * 1e-6)
        ]
        plans.append(
            dict(
                label=label,
                losses=losses,
                **{k: v for k, v in result.items() if k not in ("rows", "probes", "trace")},
            )
        )
    goal = {"existing": "coverage", "local": "cloud", "energy": "kwh"}.get(o["goal"], o["goal"])
    floor = o["coverage"] or (base["coverage"] if goal != "coverage" else 0)
    for plan in plans:
        failures = []
        if plan["coverage"] + 1e-10 < floor:
            failures.append("Coverage")
        if not plan["coverage"]:
            failures.append("No local work")
        if plan[goal] is None:
            failures.append("Missing objective data")
        if o["budget"] and (plan["cost"] is None or plan["cost"] > o["budget"]):
            failures.append("Budget or missing price")
        plan["excluded"] = ", ".join(failures)
        plan["eligible"] = not failures
    feasible = [p for p in plans if p["eligible"]]

    def rank(p):
        return (
            p[goal] * (-1 if goal in ("quality", "coverage") else 1),
            -p["coverage"],
            p["cost"] if p["cost"] is not None else float("inf"),
        )

    for p in plans:
        p["frontier"] = (
            p["eligible"]
            and p["cost"] is not None
            and not any(
                q["cost"] is not None
                and q["cost"] <= p["cost"]
                and q["coverage"] >= p["coverage"]
                and (q["cost"] < p["cost"] or q["coverage"] > p["coverage"])
                for q in feasible
            )
        )
    sensitivity = []
    if o["sensitivity"]:
        for shift in (-0.03, 0, 0.03):
            v = evaluate(state, dict(o, shift=shift), cache)
            sensitivity.append(
                dict(shift=shift, coverage=v["coverage"], opportunity=v["opportunity"])
            )
    return dict(
        minimum=floor,
        current=base,
        plans=plans,
        best=min(feasible, key=rank)["label"] if feasible else None,
        sensitivity=sensitivity,
        options=o,
        complete_systems=sorted(
            {g.gpu_type for g in state.gpus if g.gpu_type in GPU_TCO_COMPLETE_SYSTEMS}
        ),
    )
