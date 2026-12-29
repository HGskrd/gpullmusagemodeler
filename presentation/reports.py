"""Plain-text projection report.

The copy-to-clipboard report behind ``/api/projection-report``. Pure: it
takes planner state and returns a string, with no request context, so it is
characterized by golden fixtures rather than exercised through the client.
"""

from __future__ import annotations

import cloud_policy
from data import (
    MODELS,
    effective_quality,
    quality_to_aa_intelligence,
)
from data.hardware import SPARK_FABRICS
from data.use_case_modalities import model_workload_kind, workload_unit
from domain.configuration import PlannerState
from domain.settings import AUTO_MODEL_STRATEGY_LABELS
from engine.inference.parallelism import strategy_label
from engine.market.projection import compute_revenue_projection
from presentation.formatting import fmt_money, fmt_num
from presentation.model_cards import get_model_info


def _fmt_pct(value: float, decimals: int = 0) -> str:
    return f"{float(value or 0.0):.{decimals}f}%"


def _projection_diagnostic(row: dict) -> str:
    proj = row["project"]
    difficulty_index = quality_to_aa_intelligence(float(proj.difficulty))
    slo = round(float(row["min_success_rate"]) * 100)
    if row["served_pct"] > 99.5:
        msg = "Fully served internally"
        if row["any_suboptimal"]:
            msg += " via a stretched model; extra tokens spent"
        return msg
    if row.get("cloud_unavailable_lost", 0) > 0:
        fraction = row["cloud_unavailable_lost"] / row["tokens_day"]
        return (
            f"{fraction:.1%} of daily demand has no compatible cloud route after local allocation."
        )
    if row["cap_blocked_for_project"]:
        caps = ", ".join(row["requires"]) or "required capabilities"
        return f"No deployed model supplies {caps}; {round(row['leaked_pct'] + row['destroyed_pct'])}% cannot be served on-prem."
    if row.get("quality_floor_blocked_for_project"):
        mix = row.get("quality_mix_label", row.get("quality_domain_label", "General"))
        return f"No deployed model clears quality Q {row['quality_floor']:.2f} for {mix}."
    if row["slo_blocked_for_project"]:
        return f"No deployed model meets the {slo}% SLO at difficulty index {difficulty_index:.1f}."
    if row["served"] > 0 and row["spilled"] > 0:
        msg = f"Add GPUs; capacity saturated at difficulty index {difficulty_index:.1f}, {round(row['spilled_pct'])}% spills to cloud ({fmt_money(row['value_spilled'])}/day leaking)"
        if row["any_suboptimal"]:
            msg += "; some served via a stretched model"
        return msg
    if row["destroyed"] > 0 and row["cloud_blocked"]:
        return f"No compatible cloud model; {round(row['destroyed_pct'])}% of demand is shelved."
    if row["leaked"] > 0 and not row["has_compatible"]:
        return f"No compatible model deployed; {round(row['leaked_pct'])}% flees to cloud ({fmt_money(row['value_leaked'])}/day leaking)."
    if row["leaked"] > 0:
        return f"On-prem $/M exceeds the ceiling; {fmt_money(row['value_leaked'])}/day leaks."
    if row["destroyed"] > 0:
        return f"Cloud quotes exceed the budget for {row['destroyed_pct']:.1f}% of demand."
    return "No routed demand."


def _append_deployments(lines, state):
    if state.models:
        lines.extend(["", "Deployed Models"])
        for am in state.models:
            model = am.model
            pool = state.find_gpu(am.gpu_uid)
            gpu_name = pool.gpu.name if pool else "No GPU pool"
            prec = model.weight_precision_display(am.prec)
            info = get_model_info(state, am)
            if model.local_capacity_proxy:
                lines.append(
                    f"  {model.name} has no public local checkpoint. Local fit, speed and cost are hypothetical."
                )
            if info["issue"]:
                issue = info["issue"]
                lines.append(f"  {model.name} · {issue.label}. {issue.detail}")
            if am.execution_backend != "legacy" or model.spark_recipe:
                weights = info["weight_memory"]
                execution = info["execution"]
                profile = info["quant_profile"]
                lines.append(f"  Artifact for {model.name}: {am.artifact_id}")
                runtime = execution.runtime if execution else am.serving_runtime
                version = execution.runtime_version if execution else am.runtime_version
                lines.append(
                    f"  Execution: {execution.path if execution else 'unassigned'} ({runtime} {version or 'version unspecified'}); "
                    + (
                        "no KV cache or generated tokens."
                        if model.is_decision_model or model.is_embedding_model
                        else f"KV {info['kv_format']}."
                        if model.spark_recipe
                        else f"KV {info['kv_format']}; recurrent {info['recurrent_format']}."
                    )
                )
                lines.append(
                    f"  Weight storage: checkpoint {weights.checkpoint_bytes / 1e9:.3f} GB; GPU {weights.gpu_bytes / 1e9:.3f} GB; host {weights.host_bytes / 1e9:.3f} GB per copy; expansion {weights.repacking_bytes / 1e9:.3f} GB. Loading workspace unmeasured."
                )
                lines.append(
                    f"  Evidence: {profile.storage_evidence if profile else 'catalog estimate'} storage; active traffic and throughput are estimates, not benchmarks."
                )
                if execution and execution.recipe_source and not model.spark_recipe:
                    lines.append(f"  {runtime} setup: {execution.recipe_source}")
            if model.is_decision_model:
                decision = info["decision"]
                profile = model.decision_profile
                assert profile is not None
                sample = decision["sample"]
                lines.append(
                    f"- {model.name}: {model.size_label}, {prec}; {gpu_name} x{am.gpu_count}; "
                    f"single forward, zero generated tokens; {state.task_il:,} input tokens; "
                    f"1 question / 4 options; planner input cap {profile.max_sequence_length:,}"
                )
                lines.append(
                    f"  Selected weights: {model.weight_gb(am.prec):.3f} GB. {model.architecture_note}"
                )
                if sample:
                    lines.append(
                        f"  Estimated {sample.rps:.2f} requests/s = decisions/s; "
                        f"{sample.service_time * 1000:.2f} ms per batch. No generation economics."
                    )
                else:
                    lines.append("  No capacity: check input cap, allocation and working memory.")
                continue
            if model.is_embedding_model:
                ep = model.embedding_profile
                assert ep is not None
                lines.append(
                    f"- {model.name}: {model.size_label}, {prec}, {ep.mode_label}, {ep.output_dim}d"
                    f"{f' / late {ep.late_interaction_dim}d' if ep.late_interaction_dim else ''}; "
                    f"{gpu_name} x{am.gpu_count}; E {strategy_label(am.prefill_tp, am.prefill_pp, am.prefill_dp)}"
                )
                if info["embedding"] and (sample := info["embedding"]["sample"]):
                    lines.append(
                        f"  Mean input {sample.seq_len:,} tokens. Estimated {sample.rps:.5g} inputs/s, "
                        f"{sample.service_time * 1000:.3g} ms batch latency and "
                        f"{sample.batch_interval * 1000:.3g} ms between completed batches."
                    )
                if model.architecture_note:
                    lines.append(f"  Architecture assumptions: {model.architecture_note}")
                continue
            if model.realtime_profile:
                profile = model.realtime_profile
                realtime = info["realtime"]
                lines.append(
                    f"- {model.name} · {prec} · {gpu_name} x{am.gpu_count} · "
                    f"{profile.audio_chunk_seconds:g} s audio {'session' if profile.update_seconds else 'chunk'} · "
                    f"{profile.tokens_per_second:g} {profile.output_unit} assumed."
                )
                if model.architecture_note and model.architecture_note != profile.note:
                    lines.append(f"  {model.architecture_note}")
                lines.append(f"  {profile.note}")
                if realtime:
                    lines.append(
                        f"  Estimated {realtime['max_users']} real-time-equivalent audio streams. "
                        "No text-generation revenue."
                    )
                    sample = realtime["sample"]
                    if sample:
                        lines.append(
                            f"  At {sample.users} streams, estimated microbatch traversal "
                            f"{sample.chunk_latency_ms:.3f} ms per update and filled pipeline "
                            f"interval {sample.pipeline_interval_ms:.3f} ms. "
                            f"{sample.max_slots} memory slots across replicas."
                        )
                        if sample.reference_streams:
                            lines.append(
                                f"  Applied NVIDIA reference ceiling of {sample.reference_streams} streams."
                            )
                continue
            moe = ""
            if model.is_moe:
                moe = f", {model.active_params / 1e9:.1f}B active"
            lines.append(
                f"- {model.name}: {model.size_label}, {prec}, Q {effective_quality(model):.2f} effective "
                f"(raw {model.quality:.2f}, conf {model.quality_confidence:.0%}), eta {model.token_efficiency:.2f}x{moe}; "
                f"{gpu_name} x{am.gpu_count}; P {strategy_label(am.prefill_tp, am.prefill_pp, am.prefill_dp)}, "
                f"D {strategy_label(am.tp, am.pp, am.dp)}"
            )
            if reference := info["runtime_reference"]:
                lines.append(f"  {reference['summary']} {reference['source']}")
            evidence = info["quality_evidence"]
            if evidence["placeholder"]:
                lines.append("  General quality is a discounted placeholder.")
            if unmatched := evidence.get("unmatched"):
                lines.append(f"  {unmatched['reason']} {unmatched['source']}")
            if evidence["domains"]:
                results = [
                    f"{domain} {anchor.raw_score:g} ({anchor.benchmark}, {anchor.confidence:.0%} confidence)"
                    for domain, anchor in evidence["domains"].items()
                ]
                lines.append("  Domain evidence · " + " · ".join(results))
                for source in dict.fromkeys(
                    anchor.source for anchor in evidence["domains"].values()
                ):
                    lines.append(f"  {source}")
            if "images" in model.capabilities:
                lines.append(
                    "  Vision-enabled runtime required for images. Timing excludes image encoding."
                )
            if model.is_moe and not model.hybrid_moe:
                routing = (
                    f"independent top-{model.moe_active_experts} of {model.moe_routed_experts}"
                    if model.moe_routed_experts
                    else "disjoint read bound for heterogeneous layers"
                )
                lines.append(f"  Expert traffic assumes {routing} routing within each microbatch.")
            if model.architecture_note:
                lines.append(f"  Architecture assumptions: {model.architecture_note}")
                if model.hybrid_moe:
                    if info["replica_weight_gb"] is not None:
                        lines.append(
                            f"  Decode replica {info['replica_weight_gb']:.3f} GB including TP replication. "
                            f"Shortcut overlap {state.shortcut_overlap:.0%}."
                        )
                    if info["execution"]:
                        lines.append(f"  {info['execution'].note}")
                else:
                    lines.append(
                        f"  GPU-resident checkpoint: {model.gpu_weight_bytes(am.prec) / 1e9:.3f} GB"
                    )
            if recipe := model.spark_recipe:
                if memory := info["mem"]:
                    lines.append(
                        f"  Per Spark: {memory.weights / 1e9:.2f} GB weights, "
                        f"{memory.profiled_non_kv / 1e9:.2f} GB runtime and fixed state, "
                        f"{memory.kv_reserved / 1e9:.2f} GB target KV reserved within "
                        f"{memory.requested / 1e9:.2f} GB."
                    )
                lines.append(
                    f"  {recipe.runtime} recipe (reviewed {recipe.profile.captured_at}): {recipe.source}"
                )
            if info["host_memory_note"]:
                lines.append(f"  {info['host_memory_note']}")
                if (mem := info["decode_mem"]) and mem.shared_host_charge:
                    lines.append(
                        f"  Shared tables reduce KV space by {mem.shared_host_charge / 1e9:.3f} GB. "
                        f"Effective KV budget on the limiting device is {mem.kv_budget / 1e9:.3f} GB."
                    )
                lines.append(f"  Complete checkpoint: {model.weight_gb(am.prec):.3f} GB")
            spec_info = info.get("spec")
            if spec_info is not None:
                spec = spec_info
                auto_label = (
                    f"Auto selected k={spec['k']}"
                    if am.spec_k == 0 and spec["active"]
                    else (
                        f"Auto kept spec off (best candidate k={spec['k']})"
                        if spec["candidate_feasible"]
                        else f"Auto kept spec off ({spec['reason']})"
                    )
                    if am.spec_k == 0
                    else f"manual k={spec['k']}"
                )
                performance = (
                    f"modeled {spec['speedup']:.2f}x at {spec['probe_bs']} users"
                    if spec["speedup"] > 0
                    else f"no feasible candidate at {spec['probe_bs']} users"
                )
                residency = "allocated" if spec["active"] else "candidate only; not allocated"
                if spec["bundled"]:
                    draft_weights = f"draft weights included in checkpoint, {spec['draft_gb']:.2f} GB read for one draft token"
                elif model.hybrid_moe and spec["profile"].weights_in_target:
                    draft_weights = (
                        f"{spec['draft_gb']:.2f} GB read for one draft token, "
                        f"{spec['draft_resident_gb']:.2f} GB optional MTP weights ({residency})"
                    )
                else:
                    draft_weights = (
                        f"{spec['draft_resident_gb']:.2f} GB draft weights/copy ({residency})"
                    )
                    if spec["draft_resident_gb"] != spec["draft_gb"]:
                        draft_weights += f", {spec['draft_gb']:.2f} GB read for one draft token"
                lines.append(
                    f"  - Spec decoding: {spec['profile'].label}, {auto_label}, "
                    f"alpha {spec['alpha']:.2f} ({spec['alpha_source']}), tau ~{spec['tau']:.2f} tok/cycle, "
                    f"{draft_weights}, {performance}; "
                    f"{spec['verify_positions']} verification positions. {spec['anchor_note']} "
                    f"Draft, verification, KV and scheduling costs are estimates. "
                    f"Source: {spec['profile'].source}."
                )
                profile = spec["profile"]
                lines.append(f"    {profile.note}")
                if profile.evidence_url:
                    lines.append(f"    Runtime evidence: {profile.evidence_url}")


def _append_economics(lines, state, p, f, unit, short_unit):
    lines.extend(
        [
            "",
            "Economic Impact",
            f"- Owner revenue: {fmt_money(p['value_served_day'])}/day captured on your GPUs",
            f"- Owner margin: {fmt_money(p['margin_day'])}/day after {fmt_money(p['cost_day'])}/day cluster cost"
            if p["cost_day"] > 0
            else "- Owner margin: set TCO $/GPU-hr to see",
            f"- Demand: {fmt_num(f['total_tokens'])} {unit}/day across {len(state.projects)} use cases",
            f"  baseline {fmt_num(p['baseline_tokens_day'])} + latent active {fmt_num(p['latent_active_tokens_day'])}",
            f"- Served internally: {_fmt_pct(f['served_pct'])} ({fmt_num(f['served_tokens'])} {short_unit})",
            f"- Spilled to cloud: {_fmt_pct(f['spilled_pct'])} ({fmt_num(f['spilled_tokens'])} {short_unit})",
            f"- Leaked to cloud: {_fmt_pct(f['leaked_pct'])} ({fmt_num(f['leaked_tokens'])} {short_unit})",
            f"- Cloud spend lost from on-prem: {fmt_money(p['value_cloud_day'])}/day",
            f"- Destroyed: {_fmt_pct(f['destroyed_pct'])} ({fmt_num(f['destroyed_tokens'])} {short_unit})",
            f"- {'Token' if p['workload_unit'] == 'tokens' else p['workload_unit'].capitalize()} coverage: {_fmt_pct(p['token_coverage'] * 100)}"
            if not p["mixed_workload_units"]
            else "- Coverage: reported separately by workload unit (mixed portfolio).",
            f"- Value capture: {_fmt_pct(p['value_capture_rate'] * 100)}",
            f"- Revenue multiple: {p['revenue_multiple']:.2f}x"
            if p["cost_day"] > 0
            else "- Revenue multiple: set TCO $/GPU-hr to see",
            f"- CO2: {p['co2_kg_day_total']:.1f} kg/day"
            if p["co2_kg_day_total"] > 0
            else "- CO2: set GPU TDP data to see",
        ]
    )

    if p["mixed_workload_units"]:
        for volume_unit, volume in p["volumes_by_unit"].items():
            coverage = volume["served"] / volume["demand"] * 100 if volume["demand"] else 0.0
            lines.append(
                f"  {volume_unit}: {fmt_num(volume['served'])} served / "
                f"{fmt_num(volume['demand'])} requested per day ({_fmt_pct(coverage)})"
            )

    if p.get("recommendations"):
        lines.extend(["", "Best Next GPU"])
        for idx, rec in enumerate(p["recommendations"][:3], 1):
            lines.append(
                f"{idx}. +{rec['added_gpus']} {rec['gpu_name']} to {rec['model_name']}: "
                f"{fmt_money(rec['margin_gain_day'])}/day margin, "
                f"{fmt_money(rec['cloud_reduced_day'])}/day cloud avoided, "
                f"{fmt_money(rec['destroyed_reduced_day'])}/day destroyed demand recovered, "
                + (
                    "see individual workloads"
                    if p["mixed_workload_units"]
                    else f"+{fmt_num(rec['served_gain_tokens'])} {'tok' if p['workload_unit'] == 'tokens' else p['workload_unit']}/day served"
                )
            )

    if p["models"]:
        lines.extend(["", "Internal User Price ($/1M tokens)"])
        for m in p["models"]:
            if m["runnable"] and m["internal_pm"] > 0:
                blended = f"${m['internal_pm']:.2f}/M blended"
                input_price = f"in ${m['internal_input_pm']:.2f}/M"
                output_price = f"out ${m['internal_output_pm']:.2f}/M"
                price = f"{input_price}, {output_price}, {blended}"
            elif m["runnable"]:
                price = "price unavailable — set TCO $/GPU-hr"
            else:
                price = "not runnable"
            lines.append(f"- {m['name']}: {price}")


def _append_projects(lines, p):
    if p["projects"]:
        lines.extend(["", "Per Use Case"])
        for row in p["projects"]:
            proj = row["project"]
            cloud = (
                "Cloud ref: blocked"
                if row["cloud_blocked"]
                else f"Cloud ref: {row['cloud_label']} at ${row['cloud_pm']:.2f}/M"
            )
            fate = (
                f"{_fmt_pct(row['served_pct'])} served, "
                f"{_fmt_pct(row['spilled_pct'] + row['leaked_pct'])} to cloud, "
                f"{_fmt_pct(row['destroyed_pct'])} destroyed"
            )
            if proj.workload_kind != "llm":
                lines.append(
                    f"- {proj.name}: {proj.workload_kind.upper()} capacity only; "
                    + (
                        f"task {proj.task_primitive}, {proj.questions_per_request} questions/document; "
                        if proj.workload_kind == "decision"
                        else ""
                    )
                    + f"task accuracy/retries uncalibrated, no LLM quality gate; "
                    f"{row['tokens_day']:,.0f} {row['workload_unit']}/day, "
                    f"WTP ${proj.wtp_per_m:.2f}/M {row['workload_unit']}; {cloud}; {fate}."
                )
            else:
                lines.append(
                    f"- {proj.name}: {row.get('quality_mix_label', row.get('quality_domain_label', 'General'))} quality mix, "
                    f"AA difficulty index {quality_to_aa_intelligence(proj.difficulty):.1f}, SLO {round(row['min_success_rate'] * 100)}%, "
                    f"floor Q {row.get('quality_floor', 0.0):.2f}, "
                    f"empirical prefix reuse {row['prefix_hit_rate'] * 100:.0f}%, "
                    f"WTP ${proj.wtp_per_m:.2f}/M; {cloud}; {fate}."
                )
            parts = []
            if row["any_served"]:
                parts.extend(
                    [
                        f"{fmt_money(row['value_served'])}/day served",
                        f"margin {fmt_money(row['margin_day'])}/day",
                    ]
                )
            if row["value_spilled"] + row["value_leaked"] > 0:
                parts.append(
                    f"{fmt_money(row['value_spilled'] + row['value_leaked'])}/day paid to cloud"
                )
            if row["value_destroyed"] > 0:
                parts.append(f"{fmt_money(row['value_destroyed'])}/day destroyed")
            if parts:
                lines.append(f"  {', '.join(parts)}.")
            lines.append(f"  {_projection_diagnostic(row)}")
            if row["latent_unlocked"]:
                lines.append(
                    f"  Latent pool active: +{fmt_num(row['latent_active_tokens'])} tok/day "
                    f"({row['latent_activation_pct']:.0f}% of pool) at ${row['cheapest_effective_pm']:.2f}/M."
                )


def _format_projection_report_for_state(state: PlannerState, label: str) -> str:
    p = compute_revenue_projection(state)
    native = any(proj.workload_kind != "llm" for proj in state.projects)
    unit = "work units" if native else "tokens"
    short_unit = "units" if native else "tok"
    policy = cloud_policy.summary()
    f = p["fates"]
    lines = [
        label,
        "=" * len(label),
        "",
        "Deployment",
        f"- GPUs: {sum(g.count for g in state.gpus)} total, {sum(m.gpu_count for m in state.models)} assigned",
        f"- Auto model selection: {'on' if state.auto_mode else 'off'}",
        f"- Auto strategy: {AUTO_MODEL_STRATEGY_LABELS.get(getattr(state, 'auto_strategy', ''), AUTO_MODEL_STRATEGY_LABELS['balanced'])}",
        f"- gpu_mem_util: {state.mu:.2f}",
        (
            f"- Planning assumptions (uncalibrated): expert reuse {state.expert_reuse:.0%}, "
            f"link efficiency {format(state.link_eff, '.0%') if state.link_eff else 'legacy'}, "
            f"prefill/decode interference {state.pd_interference:.0%}"
        ),
        f"- Profiled non-KV runtime memory: {state.profiled_non_kv_gb:g} GB/GPU",
        f"- Empirical prefix-token reuse (portfolio average): {state.prefix_hit_rate * 100:.0f}%",
    ]
    if native:
        lines.append(
            "- Native stages estimate capacity only; accuracy/retries are uncalibrated. ASR work units are audio seconds; embedding/decision units are input tokens. Mixed totals are accounting only, not comparable tasks. Pipeline dependencies are not simulated."
        )
    if state.spec_acceptance > 0:
        lines.append(
            f"- Speculative acceptance override: {state.spec_acceptance * 100:.0f}% per-token alpha for all drafters"
        )
    gateway = cloud_policy.corpo_presets().get(getattr(state, "corpo_cloud", ""), {})
    lines.append(
        f"- Cloud gateway: {gateway.get('label', getattr(state, 'corpo_cloud', 'current'))}"
        + ("" if getattr(state, "cloud_enabled", True) else " (cloud fallback off)")
    )
    lines.append(
        "- Demand: "
        + (
            "price-driven (latent demand and willingness to pay apply)"
            if getattr(state, "price_driven_demand", False)
            else "workload as entered"
        )
        + "; served hour by hour, batch use cases fill free hours"
    )
    if state.auto_excluded:
        excluded = [MODELS[key].name if key in MODELS else key for key in state.auto_excluded]
        lines.append(f"- Excluded from auto: {', '.join(excluded)}")
    if policy["active"]:
        lines.append(
            f"- Cloud policy: active; {policy['allowed_count']}/{policy['total_count']} models allowed, "
            f"{len(policy['overridden'])} price override(s)"
        )

    if state.gpus:
        lines.append("- GPU pools:")
        for gp in state.gpus:
            g = gp.gpu
            free = state.free_gpu_for_pool(gp.uid)
            cost = (
                f"${gp.cost_per_gpu_hour:.2f}/GPU-hr" if gp.cost_per_gpu_hour > 0 else "TCO not set"
            )
            lines.append(
                f"  - {g.name}: {gp.count} GPUs ({free} free), {g.bw_tbs:.1f} TB/s, {g.vendor_label}, {cost}"
            )

            if gp.gpu_type == "DGX_SPARK":
                lines.append(
                    f"    {gp.count} separate machines · {SPARK_FABRICS[gp.spark_fabric]} · {g.inter_node_bw * 8 / 1e9:g} Gb/s per link. No rail aggregation or switch contention modeled."
                )

    _append_deployments(lines, state)
    _append_economics(lines, state, p, f, unit, short_unit)
    _append_projects(lines, p)
    if p["models"]:
        lines.extend(["", "Supply"])
        for m in p["models"]:
            status = m.get("status") or (
                "SATURATED"
                if m["saturated"]
                else ("IDLE" if m["runnable"] and m["utilization"] < 0.05 else "OK")
            )
            price = f"${m['internal_pm']:.2f}/M" if m["runnable"] and m["internal_pm"] > 0 else "-"
            kind = model_workload_kind(m["model"])
            if kind != "llm":
                lines.append(
                    f"- {m['name']}: {kind.upper()} capacity only, {m['gpu_count']} GPUs, "
                    f"placed {fmt_num(m['served_tokens'])} {workload_unit(kind)}/day, "
                    f"util {m['utilization'] * 100:.0f}%, {status}; shape-specific capacity, quality uncalibrated"
                )
                continue
            lines.append(
                f"- {m['name']}: Q {m['effective_quality'] * 100:.0f}% effective, {m['gpu_count']} GPUs, "
                f"cap {fmt_num(m['daily_tokens_cap'])} tok/day, placed {fmt_num(m['served_tokens'])}, "
                f"util {m['utilization'] * 100:.0f}%, internal {price}, {status}"
            )

    return "\n".join(lines)


def format_projection_report(state_a: PlannerState, state_b: PlannerState | None) -> str:
    title = "GPU/LLM Usage Modeler report"
    parts = [title, "=" * len(title), ""]
    parts.append(
        _format_projection_report_for_state(state_a, "Config A" if state_b else "Current Config")
    )
    if state_b:
        parts.extend(["", "", _format_projection_report_for_state(state_b, "Config B")])
    parts.extend(
        [
            "",
            "Notes",
            "Roofline estimates; continuous-batching approximation; separate prefill/decode efficiency knobs; KV capacity anchored to requested accelerator memory minus weights and profiled non-KV runtime memory.",
        ]
    )
    return "\n".join(parts).strip() + "\n"
