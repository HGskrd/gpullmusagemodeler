"""Read-only comparisons for the current layout and decode workload."""

from dataclasses import replace

from data.draft_catalog import DRAFT_REVIEW_DATE
from engine.inference.constants import SPEC_MIN_BENEFICIAL_SPEEDUP
from engine.inference.runtime import spec_optimization_for
from engine.inference.speculation import SpecRuntime, resolve_spec_runtime


def acceptance_source(spec: SpecRuntime, override: float) -> tuple[str, bool]:
    """Describe the evidence for the specific depth selected at this load."""
    if override > 0:
        return "user override", False
    if dict(spec.profile.prefix_survival_by_k).get(spec.proposed_tokens):
        return "measured prefix survival", False
    if spec.profile.measured_at(spec.k):
        return "published workload fit", False
    return "unmeasured profile prior", True


def draft_comparison(state, assignment, info):
    model = assignment.model
    deployed = bool(info["gpu"] and assignment.gpu_count and not info["issue"])
    choices = []
    for profile in model.available_spec_profiles:
        probe = None
        if deployed:
            candidate = replace(assignment, spec_method=profile.method, spec_k=0)
            probe = spec_optimization_for(state, candidate, model)
        runtime = (probe and probe.runtime) or resolve_spec_runtime(
            model, profile.method, 0, state.spec_acceptance, assignment.prec
        )
        assert runtime is not None  # The model exposes this exact method.
        choices.append(
            {
                "profile": profile,
                "source_name": "/".join(profile.source.split("/")[3:5])
                if profile.source.startswith("https://huggingface.co/")
                else "Source",
                "probe": probe,
                "weight_gb": runtime.additional_weight_bytes / 1e9,
                "basis": "override"
                if state.spec_acceptance
                else "published fit"
                if profile.measured_at(runtime.k)
                else "prior",
            }
        )
    # Keep the user's choice and deployment intact, even when Auto prefers Off.
    choices.sort(
        key=lambda c: c["probe"].speedup if c["probe"] and c["probe"].runtime else 0, reverse=True
    )
    return {
        "choices": choices,
        "date": DRAFT_REVIEW_DATE,
        "deployed": deployed,
        "threshold": f"{(SPEC_MIN_BENEFICIAL_SPEEDUP - 1) * 100:g}",
    }
