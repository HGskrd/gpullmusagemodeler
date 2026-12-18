"""Engine market allocation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple, Protocol, TypedDict

from data import (
    QUALITY_DOMAIN_LABELS,
    effective_quality,
    model_domain_anchor,
    model_profile_quality,
    normalize_quality_domain,
    normalize_quality_weights,
    quality_weights_label,
    required_quality,
    success_rate,
)
from data.task_primitives import supports_task
from data.use_case_modalities import model_workload_kind, workload_unit
from domain.demand import project_demand_multiplier
from engine.market.capacity import _deployment_capacity_for_profile, deployment_fits_request
from engine.market.demand import (
    HOURS,
    _actual_token_multiplier,
    _day_shape_shares,
    _peak_over_mean,
    latent_activation_share,
    project_workload_profile,
    request_shapes,
)
from engine.market.impact import co2_g_per_task, tokens_per_task
from engine.market.pricing import _cloud_price_per_m_in_preset
from engine.market.results import ProjectOutcome, _ProjectionContext


def classify_demand(context: _ProjectionContext) -> _ProjectionContext:
    """Order demand: interactive before batch (batch fills the hours left over), then by
    economic value and compatibility scarcity."""
    projects_sorted = sorted(
        context.projects,
        key=lambda p: (
            bool(p.batch_eligible),
            -float(p.wtp_per_m),
            -required_quality(
                float(getattr(p, "difficulty", 0.5)),
                float(getattr(p, "min_success_rate", 0.85)),
                quality_floor=float(getattr(p, "quality_floor", 0.0)),
            ),
            -len(getattr(p, "requires", frozenset()) or frozenset()),
            p.uid,
        ),
    )
    return replace(context, projects_sorted=tuple(projects_sorted))


class AllocationPolicy(Protocol):
    """Project-sized and request-bucket projections share one hourly allocator."""

    def buckets(self, projects, supply): ...
    def profile(self, p): ...
    def tariff(self, fn, difficulty, slo, floor, profile, prefix, preset, caps, domain): ...
    def quality(self, p, me, weights, domain): ...
    def capacity(self, p, me, profile): ...


@dataclass(frozen=True)
class PortfolioPolicy:
    context: _ProjectionContext

    def buckets(self, projects, supply):
        return projects

    def profile(self, p):
        return project_workload_profile(p, self.context.profile)

    def tariff(self, fn, *args):
        return fn(*args)

    def quality(self, p, me, weights, domain):
        return model_profile_quality(me["model"], weights, domain)

    def capacity(self, p, me, profile):
        prefix = min(max(float(getattr(p, "prefix_hit_rate", 0.0)), 0.0), 1.0)
        return _deployment_capacity_for_profile(
            self.context.state, me["am"], me["gpu"], profile, 1.0, prefix
        )


class Candidate(TypedDict):
    me: dict
    success_rate: float
    retry_mult: float
    token_mult: float
    shape_daily_cap: float
    shape_peak_rps: float
    shape_internal_pm: float
    effective_pm: float
    tokens_per_task: float
    co2_g_per_task_day: float
    co2_g_per_task_night: float


class Eligibility(NamedTuple):
    candidates: list[Candidate]
    runnable: bool
    capable: bool
    above_floor: bool
    meets_slo: bool


class Booking(NamedTuple):
    served: float
    by_model: list[tuple[dict, float, float, float]]
    internal_cost: float
    co2_grams: float
    affordable: bool


@dataclass(frozen=True)
class Requirements:
    difficulty: float
    slo: float
    quality_floor: float
    quality_weights: dict
    quality_domain: str
    capabilities: frozenset[str]


def _eligible_candidates(
    p,
    supply,
    policy: AllocationPolicy,
    project_profile,
    project_peak_factor,
    requirements: Requirements,
) -> Eligibility:
    # Candidate list with capability + success-rate gates. `useful tokens` = work the
    # project needs done; token efficiency affects generated/output tokens only, so the
    # actual GPU tokens burned per useful token depends on this workload's input/output mix.
    candidates: list[Candidate] = []
    runnable_seen = False
    capability_compatible_seen = False
    floor_compatible_seen = False
    slo_compatible_seen = False
    for me in supply:
        if model_workload_kind(me["model"]) != p.workload_kind:
            continue
        # The portfolio mean can exceed context even when this project fits.
        # Only the project-specific capacity probe can rule it out.
        runnable_seen = True
        if p.workload_kind == "decision" and not supports_task(me["model"], p.task_primitive):
            continue
        if not (requirements.capabilities <= me["model"].capabilities):
            continue
        capability_compatible_seen = True
        project_quality = policy.quality(
            p, me, requirements.quality_weights, requirements.quality_domain
        )
        if p.workload_kind == "llm" and project_quality + 1e-9 < requirements.quality_floor:
            continue
        floor_compatible_seen = True
        sr = success_rate(project_quality, requirements.difficulty)
        if p.workload_kind != "llm":
            # Capacity only: do not infer accuracy or retry rates from LLM quality.
            sr = 1.0
        if sr + 1e-9 < requirements.slo:
            continue
        slo_compatible_seen = True
        token_mult = _actual_token_multiplier(
            me["token_efficiency"],
            float(project_profile["in_len"]),
            float(project_profile["out_len"]),
        )
        retry_mult = 1.0 / max(sr, 1e-6)
        # Full-load daily tokens for this use case's request shape; hours are booked
        # against it below. The internal price spreads GPU cost over the tokens that
        # can be sold given when this use case's demand arrives.
        shape_daily_cap, shape_peak_rps = policy.capacity(p, me, project_profile)
        if shape_daily_cap <= 0:
            continue
        if not me["runnable"]:
            me.update(
                runnable=True,
                daily_tokens_cap=shape_daily_cap,
                peak_rps=shape_peak_rps,
                internal_pm=me["gpu_cost_day"] * 1e6 * project_peak_factor / shape_daily_cap,
            )
        shape_internal_pm = me["gpu_cost_day"] * 1e6 * project_peak_factor / shape_daily_cap
        project_tpt = tokens_per_task(
            me["model"],
            int(project_profile["in_len"]),
            int(project_profile["out_len"]),
        )
        project_tokens_per_sec = shape_peak_rps * project_tpt
        candidates.append(
            {
                "me": me,
                "success_rate": sr,
                "retry_mult": retry_mult,
                "token_mult": token_mult * retry_mult,
                "shape_daily_cap": shape_daily_cap,
                "shape_peak_rps": shape_peak_rps,
                "shape_internal_pm": shape_internal_pm,
                "effective_pm": shape_internal_pm * token_mult * retry_mult,
                "tokens_per_task": project_tpt,
                "co2_g_per_task_day": co2_g_per_task(
                    me["gpu"],
                    me["gpu_count"],
                    project_tpt,
                    project_tokens_per_sec,
                    me["grid_gco2_per_kwh_day"],
                ),
                "co2_g_per_task_night": co2_g_per_task(
                    me["gpu"],
                    me["gpu_count"],
                    project_tpt,
                    project_tokens_per_sec,
                    me["grid_gco2_per_kwh_night"],
                ),
            }
        )
    candidates.sort(key=lambda c: c["effective_pm"])

    return Eligibility(
        candidates,
        runnable_seen,
        capability_compatible_seen,
        floor_compatible_seen,
        slo_compatible_seen,
    )


def _book_hours(
    candidates: list[Candidate],
    total: float,
    hour_shares: list[float] | None,
    price_driven: bool,
    wtp: float,
    cloud_blocked: bool,
    cloud_pm: float,
) -> Booking:
    served = 0.0  # useful tokens delivered (project-perspective)
    per_model_served: list[tuple[dict, float, float, float]] = []
    internal_cost = 0.0
    co2_g_day_project = 0.0
    # Price-driven demand: never charge above WTP; if cloud is reachable, also cap at
    # cloud (the use case would buy there instead). Sizing mode has no cap: GPUs that
    # are already paid for serve whatever they can.
    if price_driven:
        price_cap = wtp if cloud_blocked else min(wtp, cloud_pm)
    else:
        price_cap = math.inf
    has_affordable_candidate = any(c["effective_pm"] <= price_cap + 1e-9 for c in candidates)
    # Hour-by-hour booking. Interactive demand arrives on its day shape and can only
    # use capacity in that hour; batch demand takes whatever hours are still free.
    demand_h = [total * share for share in hour_shares] if hour_shares is not None else None
    for c in candidates:
        me = c["me"]
        if c["effective_pm"] > price_cap:
            continue
        if total - served <= 0:
            break
        per_frac = c["shape_daily_cap"] / c["token_mult"]  # useful tokens per day-fraction
        remaining_h = me["remaining_h"]
        useful_take = 0.0
        if demand_h is None:
            free = sum(remaining_h)
            if free <= 0:
                continue
            useful_take = min(total - served, free * per_frac)
            used = useful_take / per_frac
            keep = max(0.0, 1.0 - used / free)
            for h in range(HOURS):
                remaining_h[h] *= keep
        else:
            for h in range(HOURS):
                if demand_h[h] <= 0 or remaining_h[h] <= 0:
                    continue
                take = min(demand_h[h], remaining_h[h] * per_frac)
                demand_h[h] -= take
                remaining_h[h] = max(0.0, remaining_h[h] - take / per_frac)
                useful_take += take
        if useful_take <= 0:
            continue
        actual_take = useful_take * c["token_mult"]
        fraction_used = actual_take / c["shape_daily_cap"]
        me["used_fraction"] = min(1.0, me["used_fraction"] + fraction_used)
        me["served_tokens"] += actual_take
        per_model_served.append((me, useful_take, actual_take, c["success_rate"]))
        internal_cost += (actual_take / 1e6) * c["shape_internal_pm"]
        tpt_m = c["tokens_per_task"]
        if tpt_m > 0:
            attempt_tasks = actual_take / tpt_m
            co2_day = attempt_tasks * c["co2_g_per_task_day"]
            co2_night = attempt_tasks * c["co2_g_per_task_night"]
            co2_g_day_project += co2_day
            me["served_tasks"] += attempt_tasks
            me["served_co2_g_day"] += co2_day
            me["served_co2_g_night"] += co2_night
        served += useful_take

    return Booking(
        served, per_model_served, internal_cost, co2_g_day_project, has_affordable_candidate
    )


def _classify_unserved(
    total, served, cloud_blocked, has_affordable_candidate, price_driven, cloud_pm, wtp
):
    unserved = max(0.0, total - served)
    spilled, leaked, destroyed = 0.0, 0.0, 0.0
    if unserved > 0:
        if cloud_blocked:
            # No model in the corpo catalog can serve this tier — there's no cloud to flee
            # to. The work is dropped regardless of WTP.
            destroyed = unserved
        else:
            # "Had a usable home" means a matching model exists below the project price cap.
            # If none was served, the reason can still be capacity exhaustion caused by
            # higher-priority workloads, so classify that as spill instead of wrong-model leak.
            if served > 0 or has_affordable_candidate:
                spilled = unserved
            else:
                leaked = unserved
            if price_driven and cloud_pm > wtp:
                destroyed = spilled + leaked
                spilled, leaked = 0.0, 0.0

    return spilled, leaked, destroyed


def _local_groups(state, p, supply, profile, detailed):
    """Only average shapes with identical context and memory eligibility for local capacity.

    The interactive projection estimates throughput at the request-weighted mean
    of each such group. The detailed study already probes every individual size.
    Neither path can donate a short request's context headroom to a long one.
    """
    if detailed or p.workload_kind != "llm":
        yield supply, profile, [(profile, 1.0)]
        return
    groups: dict[tuple[int, ...], list] = {}
    local = [me for me in supply if model_workload_kind(me["model"]) == "llm"]
    checks = [deployment_fits_request(state, me, p.prefix_hit_rate) for me in local]
    for shape, share in request_shapes(p):
        eligible = tuple(i for i, fits in enumerate(checks) if fits(shape))
        groups.setdefault(eligible, []).append((shape, share))
    for eligible, shapes in groups.items():
        mean = profile
        if len(groups) > 1:
            # Convert token shares back to request shares before averaging lengths.
            requests = [share / shape["tokens_per_request"] for shape, share in shapes]
            mean = {
                field: sum(shape[field] * n for (shape, _), n in zip(shapes, requests))
                / sum(requests)
                for field in ("in_len", "out_len", "tokens_per_request")
            }
        yield [local[i] for i in eligible], mean, shapes


def _tariff_groups(policy, p, shapes, requirements, preset, candidates, price_driven, enabled):
    """Quote every size before blending. Only pool identical booking decisions."""
    if p.workload_kind != "llm" or not enabled:
        yield None, 0.0, math.fsum(share for _, share in shapes)
        return
    groups: dict[tuple, list] = {}
    for shape, share in shapes:
        info, pm = policy.tariff(
            _cloud_price_per_m_in_preset,
            requirements.difficulty,
            requirements.slo,
            requirements.quality_floor,
            shape,
            p.prefix_hit_rate,
            preset,
            requirements.capabilities,
            requirements.quality_domain,
        )
        # Averages must not hide an expensive bucket crossing WTP or moving
        # ahead of a cheaper local deployment. Blocked requests stay separate.
        group: tuple = (info and info["key"],)
        if price_driven and info:
            group += (pm > p.wtp_per_m, sum(c["effective_pm"] <= pm for c in candidates))
        groups.setdefault(group, []).append((info, pm, share))
    for quotes in groups.values():
        info = quotes[0][0]
        mass = math.fsum(q[2] for q in quotes)
        pm = sum(price * share for _, price, share in quotes) / mass if info else 0.0
        yield info, pm, mass


def _combine_project_rows(rows: list[dict]) -> dict:
    """Reassemble one public row per project without re-pricing any token."""
    if len(rows) == 1 and rows[0]["cloud_blocked"]:
        return rows[0]
    row = dict(rows[0])
    for field in (
        "tokens_day",
        "served",
        "spilled",
        "leaked",
        "destroyed",
        "internal_cost_day",
        "value_served",
        "value_spilled",
        "value_leaked",
        "value_destroyed",
        "margin_day",
        "tasks_served_day",
        "co2_kg_day",
        "baseline_tokens_day",
        "latent_jobs_day",
        "latent_active_tokens",
    ):
        row[field] = math.fsum(part[field] for part in rows)
    for fate in ("served", "spilled", "leaked", "destroyed"):
        row[f"{fate}_pct"] = 100 * row[fate] / row["tokens_day"] if row["tokens_day"] else 0.0
    tasks = row["tasks_served_day"]
    row["co2_g_per_task_avg"] = row["co2_kg_day"] * 1000 / tasks if tasks else 0.0
    for field in ("any_served", "any_suboptimal", "has_compatible", "latent_close_to_unlock"):
        row[field] = any(part[field] for part in rows)
    for field in (
        "cap_blocked_for_project",
        "quality_floor_blocked_for_project",
        "slo_blocked_for_project",
        "capacity_blocked_for_project",
        "cloud_blocked",
    ):
        row[field] = all(part[field] for part in rows)
    row["latent_unlocked"] = row["latent_active_tokens"] > 1
    if row["latent_jobs_day"]:
        row["latent_activation_pct"] = 100 * row["latent_active_tokens"] / row["latent_jobs_day"]
    row["cheapest_effective_pm"] = min(
        (
            part["cheapest_effective_pm"]
            for part in rows
            if math.isfinite(part["cheapest_effective_pm"])
        ),
        default=math.nan,
    )
    models: dict[int, dict] = {}
    for part in rows:
        for served in part["per_model_served"]:
            model = models.setdefault(served["am_uid"], dict(served, tokens=0.0, actual_tokens=0.0))
            model["tokens"] += served["tokens"]
            model["actual_tokens"] += served["actual_tokens"]
    row["per_model_served"] = list(models.values())
    available = [part for part in rows if not part["cloud_blocked"]]
    if available:
        # Keep actual spend per endpoint separately from the available substitute
        # price. Some buckets may have stayed on-prem or exceeded WTP.
        routes: dict[str, dict] = {}
        for part in available:
            route = routes.setdefault(
                part["cloud_key"],
                {
                    "label": part["cloud_label"],
                    "tokens": 0.0,
                    "cost_day": 0.0,
                },
            )
            route["tokens"] += part["spilled"] + part["leaked"]
            route["cost_day"] += part["value_spilled"] + part["value_leaked"]
        row.pop("cloud_key", None)
        row["cloud_routes"] = routes
        priced = sum(part["tokens_day"] for part in available)
        row["cloud_pm"] = (
            sum(part["tokens_day"] * part["cloud_pm"] for part in available) / priced
            if priced
            else 0.0
        )
        row["cloud_label"] = " + ".join(dict.fromkeys(part["cloud_label"] for part in available))
        row["cloud_vendor"] = " + ".join(dict.fromkeys(part["cloud_vendor"] for part in available))
        row["cloud_regions"] = tuple(
            dict.fromkeys(region for part in available for region in part["cloud_regions"])
        )
        row["cloud_grid_gco2_per_kwh"] = (
            sum(part["tokens_day"] * part["cloud_grid_gco2_per_kwh"] for part in available) / priced
            if priced
            else 0.0
        )
        sources = {part["cloud_price_source"] for part in available}
        row["cloud_price_source"] = sources.pop() if len(sources) == 1 else "mixed"
        row["cloud_unavailable_tokens"] = sum(
            part["tokens_day"] for part in rows if part["cloud_blocked"]
        )
        row["cloud_unavailable_lost"] = sum(
            part["destroyed"] for part in rows if part["cloud_blocked"]
        )
        if row["cloud_unavailable_tokens"]:
            row["cloud_label"] += " (partial coverage)"
    return row


def allocate_capacity(context: _ProjectionContext, study=None) -> _ProjectionContext:
    """Route useful project demand through compatible affordable capacity."""
    state = context.state
    policy: AllocationPolicy = study if study is not None else PortfolioPolicy(context)
    corpo_cloud = context.corpo_cloud
    projects = context.projects
    price_driven = bool(getattr(state, "price_driven_demand", False))
    projects_sorted = context.projects_sorted
    supply = [dict(model_supply) for model_supply in context.supply]
    routed: dict[int, list[dict]] = {}
    for p in policy.buckets(projects_sorted, supply):
        difficulty = float(getattr(p, "difficulty", 0.5))
        slo = float(getattr(p, "min_success_rate", 0.85))
        quality_floor = float(getattr(p, "quality_floor", 0.0))
        quality_domain = normalize_quality_domain(getattr(p, "quality_domain", "general"))
        quality_weights = normalize_quality_weights(
            getattr(p, "quality_weights", None),
            quality_domain,
        )
        required_caps = frozenset(getattr(p, "requires", frozenset()) or frozenset())
        project_profile = policy.profile(p)
        project_profile["streaming_required"] = p.workload_kind == "asr" and not p.batch_eligible
        requirements = Requirements(
            difficulty, slo, quality_floor, quality_weights, quality_domain, required_caps
        )
        hour_shares = None if p.batch_eligible else _day_shape_shares(p.day_shape)
        project_peak_factor = 1.0 if hour_shares is None else _peak_over_mean(hour_shares)
        for group_supply, mean, shapes in _local_groups(
            state, p, supply, project_profile, study is not None
        ):
            eligibility = _eligible_candidates(
                p, group_supply, policy, mean, project_peak_factor, requirements
            )
            for cloud_info, cloud_pm, share in _tariff_groups(
                policy,
                p,
                shapes,
                requirements,
                corpo_cloud,
                eligibility.candidates,
                price_driven,
                state.cloud_enabled or study is not None,
            ):
                part = _book_part(
                    state,
                    p,
                    mean,
                    share,
                    eligibility,
                    requirements,
                    hour_shares,
                    price_driven,
                    cloud_info,
                    cloud_pm,
                    study,
                )
                if part is not None:
                    routed.setdefault(p.uid, []).append(part)
    project_rows = [_combine_project_rows(routed[p.uid]) for p in projects if p.uid in routed]
    return replace(
        context,
        supply=tuple(supply),
        project_outcomes=tuple(ProjectOutcome.from_dict(row) for row in project_rows),
    )


def _book_part(
    state,
    p,
    project_profile,
    share,
    eligibility,
    requirements,
    hour_shares,
    price_driven,
    cloud_info,
    cloud_pm,
    study,
) -> dict | None:
    (
        candidates,
        runnable_seen,
        capability_compatible_seen,
        floor_compatible_seen,
        slo_compatible_seen,
    ) = eligibility
    difficulty = requirements.difficulty
    slo = requirements.slo
    quality_floor = requirements.quality_floor
    quality_weights = requirements.quality_weights
    quality_domain = requirements.quality_domain
    required_caps = requirements.capabilities
    reference_pm = cloud_pm if cloud_info else None
    if not state.cloud_enabled:
        cloud_info, cloud_pm = None, 0.0
    cloud_blocked = cloud_info is None
    cloud_details = cloud_info or {}
    wtp = float(p.wtp_per_m)
    demand_scale = project_demand_multiplier(state, p) * share
    total = max(0.0, float(p.tokens_day)) * demand_scale
    # Latent demand activates smoothly around the unlock price. This keeps the configured
    # unlock as the midpoint while avoiding discontinuous portfolio demand jumps.
    baseline_tokens = total
    latent_pool = max(0.0, float(getattr(p, "latent_jobs_day", 0.0))) * demand_scale
    if not price_driven or not getattr(state, "projection_include_latent", True):
        latent_pool = 0.0
    unlock_price = float(getattr(p, "unlock_price_per_m", 0.0))
    cheapest_pm = candidates[0]["effective_pm"] if candidates else float("inf")
    latent_activation = latent_activation_share(cheapest_pm, unlock_price) if candidates else 0.0
    latent_active = latent_pool * latent_activation
    latent_unlocked = latent_active > 1.0
    total = baseline_tokens + latent_active
    served, per_model_served, internal_cost, co2_g_day_project, has_affordable_candidate = (
        _book_hours(candidates, total, hour_shares, price_driven, wtp, cloud_blocked, cloud_pm)
    )
    spilled, leaked, destroyed = _classify_unserved(
        total, served, cloud_blocked, has_affordable_candidate, price_driven, cloud_pm, wtp
    )
    # Value of internally served tokens reflects the cheapest substitute (cloud price);
    # when cloud is blocked there's no substitute, so use WTP as the realized value.
    value_basis = wtp if cloud_blocked else cloud_pm
    # useful_t is completed work; retry cost and capacity were already charged.
    if study:
        # Studies aggregate by parent workload. Avoid materializing the full
        # UI/quality evidence payload for every request-size bucket.
        study.record(
            p,
            dict(
                tokens_day=total,
                served=served,
                spilled=spilled,
                leaked=leaked,
                destroyed=destroyed,
                reference_pm=reference_pm,
                value_spilled=spilled / 1e6 * value_basis,
                value_leaked=leaked / 1e6 * value_basis,
                has_compatible=bool(candidates),
                cap_blocked_for_project=runnable_seen and not capability_compatible_seen,
                quality_floor_blocked_for_project=capability_compatible_seen
                and not floor_compatible_seen,
                slo_blocked_for_project=floor_compatible_seen and not slo_compatible_seen,
                per_model_served=[
                    dict(am_uid=m["am_uid"], tokens=t, actual_tokens=actual, success_rate=sr)
                    for m, t, actual, sr in per_model_served
                ],
            ),
        )
        return None
    value_served = sum((useful_t / 1e6) * value_basis for _, useful_t, _, _sr in per_model_served)
    baseline_tokens_per_task = max(float(project_profile["tokens_per_request"]), 1.0)
    tasks_served_day = served / baseline_tokens_per_task
    co2_g_per_task_project = (co2_g_day_project / tasks_served_day) if tasks_served_day > 0 else 0.0
    return {
        "project": p,
        "name": p.name,
        "difficulty": difficulty,
        "tokens_day": total,
        "cloud_pm": 0.0 if cloud_blocked else cloud_pm,
        "cloud_label": "blocked — no compatible cloud" if cloud_blocked else cloud_details["label"],
        "cloud_vendor": "" if cloud_blocked else cloud_details["vendor"],
        "cloud_regions": () if cloud_blocked else cloud_details.get("regions", ()),
        "cloud_grid_gco2_per_kwh": 0.0
        if cloud_blocked
        else cloud_details.get("grid_gco2_per_kwh", 0.0),
        "cloud_price_source": "" if cloud_blocked else cloud_details.get("price_source", "catalog"),
        "cloud_blocked": cloud_blocked,
        **({"cloud_key": cloud_details["key"]} if cloud_info else {}),
        "served": served,
        "spilled": spilled,
        "leaked": leaked,
        "destroyed": destroyed,
        "served_pct": (served / total * 100.0) if total > 0 else 0.0,
        "spilled_pct": (spilled / total * 100.0) if total > 0 else 0.0,
        "leaked_pct": (leaked / total * 100.0) if total > 0 else 0.0,
        "destroyed_pct": (destroyed / total * 100.0) if total > 0 else 0.0,
        "internal_cost_day": internal_cost,
        **(
            {
                "workload_kind": p.workload_kind,
                "task_primitive": p.task_primitive,
                "questions_per_request": p.questions_per_request,
                "workload_unit": workload_unit(p.workload_kind),
                "quality_status": "uncalibrated",
            }
            if p.workload_kind != "llm"
            else {}
        ),
        "quality_floor": quality_floor,
        "quality_domain": quality_domain,
        "quality_domain_label": QUALITY_DOMAIN_LABELS[quality_domain],
        "quality_weights": quality_weights,
        "quality_mix_label": quality_weights_label(quality_weights, quality_domain),
        "prefix_hit_rate": p.prefix_hit_rate,
        "value_served": value_served,
        "value_spilled": (spilled / 1e6) * value_basis,
        "value_leaked": (leaked / 1e6) * value_basis,
        "value_destroyed": (destroyed / 1e6) * value_basis,
        "margin_day": value_served - internal_cost,
        "tasks_served_day": tasks_served_day,
        "co2_kg_day": co2_g_day_project / 1000.0,
        "co2_g_per_task_avg": co2_g_per_task_project,
        "wtp_per_m": wtp,
        "requires": sorted(required_caps),
        "min_success_rate": slo,
        "has_compatible": bool(candidates),
        "cap_blocked_for_project": runnable_seen and not capability_compatible_seen,
        "quality_floor_blocked_for_project": (
            capability_compatible_seen and not floor_compatible_seen
        ),
        "slo_blocked_for_project": floor_compatible_seen and not slo_compatible_seen,
        "capacity_blocked_for_project": slo_compatible_seen and not candidates,
        # True when *any* of the actually-serving candidates isn't a near-perfect fit
        # (success_rate < ~1.0) — used by the UI to flag "served, but via a stretched model".
        "any_suboptimal": any(sr < 0.99 for *_, sr in per_model_served),
        "any_served": served > 0,
        "baseline_tokens_day": baseline_tokens,
        "latent_jobs_day": latent_pool,
        "unlock_price_per_m": unlock_price,
        "latent_unlocked": latent_unlocked,
        "latent_active_tokens": latent_active,
        "latent_activation_pct": latent_activation * 100.0,
        "cheapest_effective_pm": (math.nan if math.isinf(cheapest_pm) else cheapest_pm),
        # Diagnostic hint: cheapest is within ~1.5× of unlock price but not yet under it.
        "latent_close_to_unlock": (
            latent_pool > 0
            and unlock_price > 0
            and latent_activation < 0.50
            and bool(candidates)
            and cheapest_pm <= unlock_price * 1.5 + 1e-9
        ),
        "per_model_served": [
            {
                "am_uid": me["am_uid"],
                "name": me["model"].name,
                "tokens": useful_t,
                "actual_tokens": actual_t,
                "success_rate": sr,
                "effective_quality": model_profile_quality(
                    me["model"], quality_weights, quality_domain
                ),
                "quality_anchor": " · ".join(
                    (
                        anchor.benchmark
                        if (anchor := model_domain_anchor(me["model"], domain)) is not None
                        else f"{QUALITY_DOMAIN_LABELS[domain]} global fallback"
                    )
                    for domain in quality_weights
                ),
                "quality_components": [
                    {
                        "domain": domain,
                        "label": QUALITY_DOMAIN_LABELS[domain],
                        "weight": weight,
                        "effective_quality": effective_quality(me["model"], domain),
                        "benchmark": (
                            anchor.benchmark
                            if (anchor := model_domain_anchor(me["model"], domain)) is not None
                            else "Global quality fallback"
                        ),
                        "anchored": model_domain_anchor(me["model"], domain) is not None,
                    }
                    for domain, weight in quality_weights.items()
                ],
                "retry_mult": 1.0 / max(sr, 1e-6),
                "color": me["model"].color,
            }
            for me, useful_t, actual_t, sr in per_model_served
        ],
    }
