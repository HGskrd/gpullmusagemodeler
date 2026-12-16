"""Engine market quality."""

from __future__ import annotations

from collections import defaultdict

from data import (
    QUALITY_DOMAIN_LABELS,
    Model,
    effective_quality,
    model_domain_anchor,
    normalize_quality_domain,
    normalize_quality_weights,
)


def _portfolio_domain_quality(model: Model, projects) -> tuple[float, str, float]:
    """Demand/value-weighted quality across the active workload domain mix.

    The score is used only to shortlist and explain swap candidates; the full
    projection simulation still decides the recommendation economics.
    """
    weights: dict[str, float] = defaultdict(float)
    for project in projects:
        domain = normalize_quality_domain(getattr(project, "quality_domain", "general"))
        project_weights = normalize_quality_weights(
            getattr(project, "quality_weights", None),
            domain,
        )
        demand = max(0.0, float(getattr(project, "tokens_day", 0.0) or 0.0))
        latent = 0.25 * max(0.0, float(getattr(project, "latent_jobs_day", 0.0) or 0.0))
        value = max(0.01, float(getattr(project, "wtp_per_m", 0.0) or 0.0))
        project_weight = (demand + latent) * value
        for component_domain, component_weight in project_weights.items():
            weights[component_domain] += project_weight * component_weight
    if not weights or sum(weights.values()) <= 0:
        return effective_quality(model), QUALITY_DOMAIN_LABELS["general"], 0.0

    total = sum(weights.values())
    score = (
        sum(effective_quality(model, domain) * weight for domain, weight in weights.items()) / total
    )
    anchored = (
        sum(
            weight
            for domain, weight in weights.items()
            if model_domain_anchor(model, domain) is not None
        )
        / total
    )
    ranked = sorted(weights.items(), key=lambda item: (-item[1], item[0]))
    labels = [
        f"{QUALITY_DOMAIN_LABELS[domain]} {weight / total:.0%}" for domain, weight in ranked[:3]
    ]
    return score, " · ".join(labels), anchored
