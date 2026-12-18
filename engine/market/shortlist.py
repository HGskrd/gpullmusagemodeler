"""Engine market shortlist."""

from __future__ import annotations

from data import (
    MODELS,
    Model,
)
from engine.market.quality import _portfolio_domain_quality


def _model_kind_for_swap(model: Model) -> str:
    if model.is_decision_model:
        return "decision"
    if getattr(model, "embedding_profile", None) is not None:
        return "embedding"
    if getattr(model, "is_asr_model", False):
        return "asr"
    return "llm"


def _swap_candidate_shortlist(current: Model, state, current_kind: str, per_slot_cap: int):
    current_quality, _, _ = _portfolio_domain_quality(current, state.projects)
    candidates = []
    for cand_key, cand in MODELS.items():
        if (
            cand_key == current.key
            or cand.local_capacity_proxy
            or getattr(cand, "hidden", False)
            or _model_kind_for_swap(cand) != current_kind
        ):
            continue
        portfolio_quality, _, _ = _portfolio_domain_quality(cand, state.projects)
        candidates.append((cand_key, cand, portfolio_quality))

    cap = max(1, int(per_slot_cap))
    nearest_n = max(1, cap // 2)
    quality_n = max(1, cap // 4)
    efficient_n = max(1, cap - nearest_n - quality_n)
    selected: list[tuple[str, Model, float]] = []
    seen: set[str] = set()
    groups = (
        sorted(candidates, key=lambda row: (abs(row[2] - current_quality), row[0]))[:nearest_n],
        sorted(
            candidates,
            key=lambda row: (
                -_portfolio_domain_quality(row[1], state.projects)[2],
                -row[2],
                row[0],
            ),
        )[:quality_n],
        sorted(
            candidates,
            key=lambda row: (
                row[1].active_params / max(float(row[1].token_efficiency), 1e-6),
                -row[2],
                row[0],
            ),
        )[:efficient_n],
    )
    for group in groups:
        for row in group:
            if row[0] not in seen:
                seen.add(row[0])
                selected.append(row)
    if len(selected) < cap:
        for row in sorted(candidates, key=lambda item: (abs(item[2] - current_quality), item[0])):
            if row[0] not in seen:
                seen.add(row[0])
                selected.append(row)
            if len(selected) >= cap:
                break
    return selected[:cap]
