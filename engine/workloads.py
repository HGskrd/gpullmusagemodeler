"""Detailed planning on detached request buckets using the planner's hourly allocator."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
from dataclasses import asdict

from data import DIST_PRESETS, INPUT_BUCKETS, OUTPUT_BUCKETS, model_profile_quality
from data.use_case_modalities import workload_unit
from domain.demand import project_demand_multiplier
from engine.evidence import calibration, digest, mixed_trace, queue_trace
from engine.inference.constants import DATA_BATCH_SIZES
from engine.inference.processing import DataPhases, compute_data, compute_data_capacity
from engine.inference.runtime import spec_runtime_for
from engine.inference.sweeps import batch_axis_sweep
from engine.market.allocation import allocate_capacity, classify_demand
from engine.market.capacity import native_deployment_capacity
from engine.market.demand import project_workload_profile
from engine.market.supply import build_supply
from engine.study_cache import StudyResources


def shapes(project):
    if project.workload_kind != "llm":
        yield project_workload_profile(project, {}), 1.0
        return
    a = DIST_PRESETS.get(project.in_pre, DIST_PRESETS["Chat"])["in"]
    b = DIST_PRESETS.get(project.out_pre, DIST_PRESETS["Chat"])["out"]
    pairs = [
        (i.length, j.length, x * y)
        for i, x in zip(INPUT_BUCKETS, a)
        for j, y in zip(OUTPUT_BUCKETS, b)
        if x * y
    ]
    mass = sum((i + j) * w for i, j, w in pairs)
    for i, j, w in pairs:
        yield dict(in_len=i, out_len=j, tokens_per_request=i + j), (i + j) * w / mass


def probe(state, me, profile, prefix, opt, phases, spec) -> dict | None:
    am, g = me["am"], me["gpu"]
    il, ol = int(profile["in_len"]), int(profile["out_len"])
    pre = (am.prefill_tp, am.prefill_pp, am.prefill_dp)
    dec = (am.tp, am.pp, am.dp)
    args = (
        il,
        ol,
        g,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        prefix,
        state.prefill_efficiency,
        state.decode_efficiency,
        spec,
    )
    model = me["model"]
    cap = compute_data_capacity(model, pre, dec, *args, phases=phases)
    if cap <= 0:
        return None
    peak = best = 0.0
    point: dict = {}
    for bs in batch_axis_sweep([cap], DATA_BATCH_SIZES):
        if bs > cap:
            continue
        d = compute_data(model, pre, dec, bs, *args, phases=phases)
        if not d or d.rps <= 0:
            continue
        peak = max(peak, d.rps)
        speed = 1000 / max(1e-12, d.step_ms)
        if d.rps > best and (not opt["ttft"] or d.ttft_ms <= opt["ttft"]) and speed >= opt["speed"]:
            best = d.rps
            point = dict(
                batch=bs,
                ttft_ms=d.ttft_ms,
                tokens_s=speed,
                response_s=(d.ttft_ms + d.step_ms * ol) / 1000,
            )
    if not peak:
        return None
    config = vars(am).copy()
    for k in ("uid", "gpu_uid"):
        config.pop(k)
    point.update(
        model=am.model_key,
        gpu=g.key,
        input=il,
        output=ol,
        prefix=prefix,
        layout=config,
        topology=[g.node_size, g.scale_up_p2p_bw_bidir, g.inter_node_bw],
        peak=peak,
        rps=best,
    )
    # Keep identity independent of predictions, including after a formula update.
    point["id"] = digest(
        {
            k: point[k]
            for k in ("gpu", "input", "output", "prefix", "layout", "topology", "batch")
            if k in point
        }
    )
    return point


class WorkloadStudy:
    def __init__(self, state, opt: dict, cache: dict) -> None:
        self.state = state
        self.opt = opt
        self.records: dict[str, list] = defaultdict(list)
        for record in opt["records"]:
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("id"), str)
                or not isinstance(record.get("holdout", False), bool)
            ):
                raise ValueError("Measurements need a probe id and optional boolean holdout.")
            self.records[record["id"]].append(record)
        self.resources: StudyResources = cache["resources"]
        self.pricing = cache["pricing"]
        self.phases: dict = cache["phases"]
        self.quality_cache: dict = {}
        self.specs: dict = {}
        self.project_points: dict = {}
        self.attempts: list = []
        self.parents: dict[int, int] = {}
        self.profiles: dict[int, dict] = {}
        self.totals: dict[int, Counter] = defaultdict(Counter)
        self.reasons: dict[int, Counter] = defaultdict(Counter)
        self.gaps: dict[int, float] = {}
        self.probes: dict[str, dict] = {}
        self.used: dict[tuple[int, int], dict] = {}
        self.blocked: dict[int, set] = defaultdict(set)
        self.scores: dict[tuple[int, int], float] = {}
        self.fits: dict[str, dict] = {}
        self.chain = opt["chain"]
        self.links = {stage["uid"]: stage for stage in self.chain}
        self.previous = {b["uid"]: a["uid"] for a, b in zip(self.chain, self.chain[1:])}
        self.factors: dict[int, float] = {}

    def buckets(self, projects, supply):
        """Replay a project only if every deployment starts with identical free hours.

        An edit that changes consumption invalidates dependent later workloads.
        Replaying attempts in order also preserves floating point summation order.
        """
        sequence = 0
        settings = digest(
            [
                [
                    self.opt[k]
                    for k in (
                        "growth",
                        "util",
                        "ttft",
                        "speed",
                        "shift",
                        "quality",
                        "chain",
                        "records",
                    )
                ],
                self.pricing,
                self.state.cloud_enabled,
                self.state.corpo_cloud,
                self.state.projection_include_latent,
                self.state.price_driven_demand,
                [(self.identities[m["am_uid"]], m["gpu_cost_day"]) for m in supply],
            ]
        )

        ordered = sorted(
            projects,
            key=lambda p: list(self.links).index(p.uid) if p.uid in self.links else len(self.links),
        )
        for parent in ordered:
            parent_id = parent.uid
            previous = self.previous.get(parent_id)
            prior = self.totals.get(previous) if previous is not None else None
            before = tuple((tuple(m["remaining_h"]), m["used_fraction"]) for m in supply)
            key = (
                settings,
                digest(
                    [
                        # Generated IDs change between tabs. Only linked stages
                        # and project-specific evaluations refer to them.
                        vars(parent)
                        if self.chain or self.opt["quality"]
                        else dict(vars(parent), uid=0),
                        project_demand_multiplier(self.state, parent),
                        prior,
                    ]
                ),
                before,
            )
            cached = self.resources.projects.get(key)
            if cached is not None:
                totals, reasons, gap, after, points, attempts = cached
                self.totals[parent_id] = totals
                self.reasons[parent_id] = reasons
                if gap is not None:
                    self.gaps[parent_id] = gap
                for m, (remaining, busy) in zip(supply, after):
                    m["remaining_h"] = list(remaining)
                    m["used_fraction"] = busy
                for pid, (pt, fit) in points.items():
                    self.probes[pid] = pt
                    if fit:
                        self.fits[pid] = fit
                for index, pid, n in attempts:
                    self.charge(supply[index]["am_uid"], pid, parent.batch_eligible, n)
                continue
            self.project_points = {}
            self.attempts = []
            for profile, share in shapes(parent):
                sequence += 1
                uid = sequence
                self.parents[uid] = parent.uid
                self.profiles[uid] = dict(**profile, share=share)
                # Avoid Project.__post_init__ reapplying a whole-project scale or
                # clamping a tiny bucket to the project editor's volume limits.
                part = copy(parent)
                part.uid = uid
                part.tokens_day *= share * self.opt["growth"]
                part.latent_jobs_day *= share * self.opt["growth"]
                yield part
            after = tuple((tuple(m["remaining_h"]), m["used_fraction"]) for m in supply)
            self.resources.projects.put(
                key,
                (
                    self.totals[parent_id],
                    self.reasons[parent_id],
                    self.gaps.get(parent_id),
                    after,
                    self.project_points,
                    self.attempts,
                ),
            )

    def charge(self, uid, pid, batch, n):
        self.loads[uid, pid] += n
        self.mix[uid, pid, batch] += n

    def tariff(self, fn, difficulty, slo, floor, profile, prefix, preset, caps, domain):
        key = (
            self.pricing,
            difficulty,
            slo,
            floor,
            tuple(profile.items()),
            prefix,
            preset,
            caps,
            domain,
        )
        memo = self.resources.tariffs
        result = memo.get(key)
        if result is None:
            result = memo.put(
                key, fn(difficulty, slo, floor, profile, prefix, preset, caps, domain)
            )
        return result

    def profile(self, p):
        uid = self.parents[p.uid]
        if uid in self.previous:
            prior = self.totals[self.previous[uid]]
            completed = prior["served"] + prior["cloud"]
            if uid not in self.factors:
                self.factors[uid] = completed * self.links[uid]["ratio"]
                if self.factors[uid] > 1e20:
                    raise ValueError("Pipeline output exceeds the supported daily volume.")
            p.tokens_day = self.factors[uid] * self.profiles[p.uid]["share"]
            p.scale_locked = True
            p.latent_jobs_day = 0
        return self.profiles[p.uid]

    def quality(self, p, me, weights, domain):
        uid = self.parents[p.uid]
        key = f"{uid}/{me['model'].key}"
        pair = (uid, me["am_uid"])
        if pair not in self.quality_cache:
            self.quality_cache[pair] = model_profile_quality(me["model"], weights, domain)
        q = self.opt["quality"].get(key, self.quality_cache[pair])
        if p.workload_kind == "llm":
            q = max(0.0, min(1.0, q + self.opt["shift"]))
            self.gaps[uid] = max(self.gaps.get(uid, -1), q - p.quality_floor)
        self.scores[p.uid, me["am_uid"]] = q
        return q

    def capacity(self, p, me, profile):
        am = me["am"]
        memo = self.resources.points
        if p.workload_kind != "llm":
            native_key = (self.identities[am.uid], digest(profile))
            native = memo.get(native_key)
            if native is None:
                native = memo.put(
                    native_key, native_deployment_capacity(self.state, am, me["gpu"], profile)
                )
            daily, rps = native
            if not daily:
                self.blocked[p.uid].add("Native limits or streaming")
            return daily * self.opt["util"], rps
        il, ol = profile["in_len"], profile["out_len"]
        if il + ol > am.model.max_context_tokens:
            self.blocked[p.uid].add("Context")
            return 0.0, 0.0
        identity = self.identities[am.uid]
        key = (identity, il, ol, p.prefix_hit_rate, self.opt["ttft"], self.opt["speed"])
        point = memo.get(key, False)
        if point is False:
            if identity not in self.phases:
                self.phases[identity] = DataPhases({}, {})
            point = memo.put(
                key,
                probe(
                    self.state,
                    me,
                    profile,
                    p.prefix_hit_rate,
                    self.opt,
                    self.phases[identity],
                    self.specs[am.uid],
                ),
            )
        if not point or not point["rps"]:
            self.blocked[p.uid].add("Latency" if point else "Memory or format")
            return 0.0, 0.0
        pid = point["id"]
        if pid not in self.probes:
            self.probes[pid] = point
            self.fits.update(calibration(self.records[pid], {pid: point}))
        fit = self.fits.get(pid)
        self.project_points[pid] = (point, fit)
        rps = fit["median"] if fit and fit["n"] >= 3 else point["rps"]
        self.used[p.uid, am.uid] = point
        return rps * 86400 * (il + ol) * self.opt["util"], rps

    def record(self, p, row):
        uid = self.parents[p.uid]
        t = self.totals[uid]
        shape = self.profiles[p.uid]
        mass = shape["tokens_per_request"]
        demand = row["tokens_day"]
        local = row["served"]
        cloud = row["spilled"] + row["leaked"]
        t.update(
            demand=demand,
            served=local,
            cloud=cloud,
            lost=row["destroyed"],
            requests=demand / mass,
            local_requests=local / mass,
            api=row["value_spilled"] + row["value_leaked"],
            business=local * p.wtp_per_m / 1e6,
            opportunity=row["destroyed"] * p.wtp_per_m / 1e6,
            avoided=local * (row["reference_pm"] or 0) / 1e6,
            unpriced=local if row["reference_pm"] is None else 0,
        )
        for part in row["per_model_served"]:
            key = p.uid, part["am_uid"]
            point = self.used.get(key)
            if point:
                n = part["tokens"] / mass
                t.update(llm=n, quality=n * self.scores[key], latency=n * point["response_s"])
                attempts = part["actual_tokens"] / mass
                self.attempts.append((self.indices[key[1]], point["id"], attempts))
                self.charge(key[1], point["id"], p.batch_eligible, attempts)
        if demand - local > max(1e-6, demand * 1e-10):
            reason = next(
                (
                    msg
                    for flag, msg in [
                        ("quality_floor", "Quality floor"),
                        ("slo", "Success rate"),
                        ("cap", "Capability"),
                    ]
                    if row[flag + "_blocked_for_project"]
                ),
                None,
            )
            if row["has_compatible"]:
                reason = (
                    "Capacity"
                    if local or not self.state.price_driven_demand
                    else "Price or capacity"
                )
            self.reasons[uid][
                reason or " / ".join(sorted(self.blocked[p.uid])) or "Missing deployment"
            ] += demand - local

    def run(self) -> tuple:
        ctx = classify_demand(build_supply(self.state))
        self.identities = {}
        self.indices = {}
        env = [
            self.state.mu,
            self.state.profiled_non_kv_gb,
            asdict(self.state.prefill_efficiency),
            asdict(self.state.decode_efficiency),
        ]
        for idx, me in enumerate(ctx.supply):
            am = me["am"]
            self.indices[am.uid] = idx
            spec = spec_runtime_for(self.state, am, me["model"])
            self.specs[am.uid] = spec
            self.identities[am.uid] = digest(
                [
                    env,
                    dict(asdict(am), uid=0, gpu_uid=0),
                    asdict(me["gpu"]),
                    repr(me["model"]),
                    spec,
                ]
            )
        self.loads: Counter = Counter()
        self.mix: Counter = Counter()
        result = allocate_capacity(ctx, self)
        rows = []
        for p in self.state.projects:
            t = self.totals[p.uid]
            rows.append(
                dict(
                    uid=p.uid,
                    name=p.name,
                    unit=workload_unit(p.workload_kind),
                    **t,
                    reasons=dict(self.reasons[p.uid]),
                    gap=self.gaps.get(p.uid),
                )
            )
        busy = {me["am_uid"]: me["used_fraction"] for me in result.supply}
        probes = []
        volumes: Counter = Counter()
        for (_, pid), load in self.loads.items():
            volumes[pid] += load
        for pid, pt in self.probes.items():
            fit = self.fits.get(pid)
            rate = fit["median"] if fit and fit["n"] >= 3 else pt["rps"]
            probes.append(
                dict(**pt, fit=fit, operating=rate * self.opt["util"], requests=volumes[pid])
            )
        probes.sort(key=lambda item: -item["requests"])
        trace = None
        if probes and self.opt["simulate"]:
            top = probes[0]
            arrival = (
                max((v for (_, key), v in self.loads.items() if key == top["id"]), default=0)
                / 86400
            )
            trace = queue_trace(top["operating"], arrival, self.opt["burst"], 600, self.opt["wait"])
            trace["mixed"] = mixed_trace(
                self.mix,
                {p["id"]: p["operating"] for p in probes},
                self.opt["burst"],
                self.opt["wait"],
            )
        return rows, busy, probes, trace
