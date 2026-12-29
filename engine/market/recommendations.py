"""Engine market recommendations."""

from __future__ import annotations

import copy

from data import (
    default_artifact_id,
    effective_quality,
)
from engine.inference.constants import MARGINAL_RECOMMENDATION_LIMIT
from engine.inference.runtime import spec_runtime_for
from engine.inference.strategies import default_strategy, valid_strategies
from engine.inference.sweeps import iter_resolved_models
from engine.market.projection import compute_revenue_projection
from engine.market.quality import _portfolio_domain_quality
from engine.market.shortlist import _model_kind_for_swap, _swap_candidate_shortlist


def marginal_model_swap_recommendations(
    state,
    base_margin: float,
    base_cloud: float,
    base_destroyed: float,
    base_served_tokens: float,
    per_slot_cap: int = 20,
) -> list[dict]:
    """Estimate the best same-hardware model replacements for current deployments.

    Complement to _marginal_gpu_recommendations: instead of adding a GPU to an
    existing assignment, swap the deployed model for another catalog model of the
    same kind on the same GPUs, retune topology, and rescore the projection.
    Candidates combine the nearest portfolio-domain quality, the strongest domain
    quality, and the smallest inference work size, then are capped per slot to bound
    runtime. Scoring mirrors the GPU expansion recommender.
    """
    rows: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for am, _gpu in iter_resolved_models(state):
        key = (am.uid, am.gpu_uid)
        if key in seen:
            continue
        seen.add(key)
        current = am.model
        current_kind = _model_kind_for_swap(current)
        pool = _swap_candidate_shortlist(current, state, current_kind, per_slot_cap)
        current_portfolio_quality, quality_mix, current_anchor_share = _portfolio_domain_quality(
            current, state.projects
        )
        evaluated = 0
        for cand_key, cand, candidate_portfolio_quality in pool:
            if evaluated >= per_slot_cap:
                break
            sim = copy.deepcopy(state)
            sim_am = next((m for m in sim.models if m.uid == am.uid), None)
            sim_gp = next((gp for gp in sim.gpus if gp.uid == am.gpu_uid), None)
            if sim_am is None or sim_gp is None:
                continue
            sim_am.model_key = cand_key
            # Keep the deployment's precision when the candidate supports it;
            # fall back to bf16 rather than discarding a viable swap outright.
            chosen_prec = None
            chosen_spec = None
            for prec in (sim_am.prec, "bf16"):
                sim_am.prec = prec
                sim_am.artifact_id = default_artifact_id(cand, prec)
                spec = spec_runtime_for(sim, sim_am, sim_am.model)
                if valid_strategies(
                    sim_am.model,
                    sim_am.gpu_count,
                    sim_gp.gpu,
                    sim.mu,
                    sim.profiled_non_kv_gb,
                    prec,
                    spec,
                ):
                    chosen_prec = prec
                    chosen_spec = spec
                    break
            if chosen_prec is None:
                continue
            evaluated += 1
            strategy = default_strategy(
                sim_am.model,
                sim_am.gpu_count,
                sim_gp.gpu,
                sim.mu,
                sim.profiled_non_kv_gb,
                chosen_prec,
                chosen_spec,
            )
            sim_am.tp, sim_am.pp, sim_am.dp = strategy
            sim_am.prefill_tp, sim_am.prefill_pp, sim_am.prefill_dp = strategy

            projected = compute_revenue_projection(sim, include_recommendations=False)
            candidate_portfolio_quality, _, candidate_anchor_share = _portfolio_domain_quality(
                cand, state.projects
            )
            margin_gain = projected["margin_day"] - base_margin
            cloud_reduced = max(0.0, base_cloud - projected["value_cloud_day"])
            destroyed_reduced = max(0.0, base_destroyed - projected["value_destroyed_day"])
            score = margin_gain + 0.25 * cloud_reduced + 0.50 * destroyed_reduced
            if score <= 0 and margin_gain <= 0 and cloud_reduced <= 0 and destroyed_reduced <= 0:
                continue
            rows.append(
                {
                    "am_uid": am.uid,
                    "current_key": am.model_key,
                    "current_name": current.name,
                    "candidate_key": cand_key,
                    "candidate_name": cand.name,
                    "gpu_name": sim_gp.gpu.name,
                    "gpu_count": sim_am.gpu_count,
                    "current_quality": current_portfolio_quality,
                    "candidate_quality": candidate_portfolio_quality,
                    "current_global_quality": effective_quality(current),
                    "candidate_global_quality": effective_quality(cand),
                    "quality_mix": quality_mix,
                    "current_anchor_share": current_anchor_share,
                    "candidate_anchor_share": candidate_anchor_share,
                    "prec": chosen_prec,
                    "margin_gain_day": margin_gain,
                    "cloud_reduced_day": cloud_reduced,
                    "destroyed_reduced_day": destroyed_reduced,
                    "served_gain_tokens": max(
                        0.0, projected["fates"]["served_tokens"] - base_served_tokens
                    ),
                    "margin_before_day": base_margin,
                    "margin_after_day": projected["margin_day"],
                    "cloud_before_day": base_cloud,
                    "cloud_after_day": projected["value_cloud_day"],
                    "destroyed_before_day": base_destroyed,
                    "destroyed_after_day": projected["value_destroyed_day"],
                    "served_before_tokens": base_served_tokens,
                    "served_after_tokens": projected["fates"]["served_tokens"],
                    "score": score,
                }
            )

    rows.sort(key=lambda r: (-r["score"], -r["margin_gain_day"], r["candidate_name"]))
    return rows[:MARGINAL_RECOMMENDATION_LIMIT]
