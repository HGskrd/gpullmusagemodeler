"""Engine inference speculation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

from data import (
    Model,
    SpeculativeProfile,
    normalize_precision,
)


@dataclass(frozen=True)
class SpecRuntime:
    """Resolved speculative-decoding configuration for one deployment."""

    profile: SpeculativeProfile
    k: int  # speculative tokens proposed per cycle
    alpha: float  # per-token acceptance probability
    tau: float  # expected tokens emitted per cycle (accepted prefix + bonus token)
    passes: int  # draft forward passes per cycle
    draft_weight_bytes: float  # drafter weight footprint read per draft pass
    draft_active_params: float  # per-token active drafter parameters (MoE-aware)
    auto_selected: bool = False
    probe_speedup: float = 1.0
    proposed_tokens: int = 0
    prefix_survival: tuple[float, ...] = ()

    # Optional checkpoint modules have separate residency and per-pass reads.
    resident_draft_bytes: float | None = None

    @property
    def additional_weight_bytes(self) -> float:
        """Exclude shared embeddings and logits when loading a bundled module."""
        return (
            self.draft_weight_bytes
            if self.resident_draft_bytes is None
            else self.resident_draft_bytes
        )


@dataclass(frozen=True)
class SpecOptimization:
    """Result of comparing all feasible draft depths with speculative decode off."""

    runtime: Optional[SpecRuntime]
    selected_k: int
    speedup: float
    beneficial: bool
    reason: str
    probe_concurrency: int


def spec_acceptance_len(alpha: float, k: int) -> float:
    """Expected tokens per cycle for a chain of k drafts: accepted prefix + bonus.

    Real drafters verify trees (EAGLE-3) or blocks (DFlash), so profile alphas are
    fitted to measured acceptance lengths at their default k; this chain formula is
    the documented conservative approximation when k moves off that default.
    """
    k = max(int(k), 0)
    alpha = min(max(float(alpha), 0.0), 1.0)
    if alpha >= 1.0:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def spec_prefix_survival(
    alpha: float, k: int, measured: tuple[float, ...] = ()
) -> tuple[float, ...]:
    """Validate measured survival or preserve the legacy geometric fallback."""
    if measured:
        if len(measured) < k:
            raise ValueError("prefix survival curve is shorter than verification length")
        previous = 1.0
        for probability in measured:
            if not math.isfinite(probability) or not 0 <= probability <= previous:
                raise ValueError("prefix survival must be finite, decreasing probabilities")
            previous = probability
        return measured[:k]
    return tuple(alpha**j for j in range(1, k + 1))


def spec_finite_output_tau(
    alpha: float, k: int, output_tokens: int, survival: tuple[float, ...] = ()
) -> float:
    """Expected emitted tokens/cycle including final partial-cycle waste.

    A cycle emits one through k+1 tokens. This small renewal recurrence prevents
    one-token and short responses from receiving an asymptotic long-generation
    speculative speedup.
    """
    n = max(int(output_tokens), 1)
    k = min(max(int(k), 0), n - 1)
    alpha = min(max(float(alpha), 0.0), 1.0)
    if k <= 0:
        return 1.0
    prefix = (1.0,) + spec_prefix_survival(alpha, k, survival)
    expected_cycles = [0.0] * (n + 1)
    for remaining in range(1, n + 1):
        cycle_k = min(k, remaining - 1)
        total = 1.0
        for emitted in range(1, cycle_k + 1):
            probability = prefix[emitted - 1] - prefix[emitted]
            total += probability * expected_cycles[remaining - emitted]
        total += prefix[cycle_k] * expected_cycles[max(remaining - cycle_k - 1, 0)]
        expected_cycles[remaining] = total
    return n / expected_cycles[n]


def resolve_spec_runtime(
    m: Model,
    method: str,
    spec_k: int,
    alpha_override: float,
    prec: str,
) -> Optional[SpecRuntime]:
    if not method or method == "off":
        return None
    profile = next((p for p in m.available_spec_profiles if p.method == method), None)
    if profile is None:
        return None
    requested_k = min(max(int(spec_k if spec_k > 0 else profile.default_k), 1), 32)
    supported_ks = tuple(
        sorted({int(k) for k in getattr(profile, "supported_ks", ()) if 1 <= int(k) <= 32})
    )
    k = (
        min(supported_ks, key=lambda candidate: (abs(candidate - requested_k), candidate))
        if supported_ks
        else requested_k
    )
    calibrated_alphas = dict(getattr(profile, "acceptance_alpha_by_k", ()))
    profile_alpha = calibrated_alphas.get(k, profile.acceptance_alpha)
    alpha = min(max(float(alpha_override if alpha_override > 0 else profile_alpha), 0.0), 1.0)
    proposed = getattr(profile, "proposed_tokens", 0) or k
    if proposed < k:
        raise ValueError("verification length exceeds proposed candidates")
    measured = dict(getattr(profile, "prefix_survival_by_k", ())).get(proposed, ())
    survival = spec_prefix_survival(alpha, k, () if alpha_override > 0 else measured)
    passes = 1 if profile.parallel_draft else proposed
    # Draft weights share the target's served precision: scale by the target's
    # average bytes/param at this precision (mixed-precision LUTs included),
    # unless the native draft module has a precision-specific measured size.
    avg_bpp = m.weight_bytes(prec) / m.total_params if m.total_params > 0 else 2.0
    exact_by_precision = dict(getattr(profile, "exact_weight_bytes_by_precision", ()))
    exact_weight_bytes = exact_by_precision.get(normalize_precision(prec), 0.0)
    legacy_exact_weight_bytes = getattr(profile, "exact_weight_bytes", 0.0)
    active_params = getattr(profile, "active_params", 0.0) or profile.draft_params
    resident = None
    if m.hybrid_moe and profile.weights_in_target:
        # The checkpoint contains the optional MTP module. Its unique tensors
        # are loaded only for MTP. Embeddings and the output head are shared.
        bpp = m.conversion_bpp(prec)
        resident = m.hybrid_moe.draft.bytes(1, bpp)
        draft_weight_bytes = m.hybrid_moe.draft.bytes(
            1, bpp, m.moe_active_experts / m.moe_routed_experts
        ) + (m.hybrid_moe.vocab_size + 1) * m.hidden_size * (bpp or 2)
        profile = replace(profile, draft_kv_bytes=m.kv_cache_bytes_per_elem(prec))
    else:
        draft_weight_bytes = (
            exact_weight_bytes or legacy_exact_weight_bytes or profile.draft_params * avg_bpp
        )
    return SpecRuntime(
        profile=profile,
        k=k,
        alpha=alpha,
        tau=1.0 + sum(survival),
        proposed_tokens=proposed,
        prefix_survival=survival,
        passes=passes,
        draft_weight_bytes=draft_weight_bytes,
        draft_active_params=active_params,
        resident_draft_bytes=resident,
    )
