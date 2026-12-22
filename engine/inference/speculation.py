"""Engine inference speculation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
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
    draft_weight_bytes: float  # single-position weight reads, including shared projections
    draft_active_params: float  # per-token active drafter parameters (MoE-aware)
    auto_selected: bool = False
    probe_speedup: float = 1.0
    proposed_tokens: int = 0
    prefix_survival: tuple[float, ...] = ()

    # Optional checkpoint modules have separate residency and per-pass reads.
    resident_draft_bytes: float | None = None
    inactive_expert_bytes: float = 0.0
    lookup_bytes: float = 0.0
    anchor_note: str = ""

    @property
    def additional_weight_bytes(self) -> float:
        """Exclude shared embeddings and logits when loading a bundled module."""
        return (
            self.draft_weight_bytes
            if self.resident_draft_bytes is None
            else self.resident_draft_bytes
        )

    def supports_context(self, tokens: float) -> bool:
        limit = self.profile.draft_max_context
        return not limit or tokens <= limit

    def weight_reads(
        self, m: Model, positions: int, *, prefill: bool = False, reuse: float = 1.0
    ) -> float:
        """One pass over a batch of positions, before TP sharding."""
        if positions <= 0:
            return 0.0
        groups = self.profile.draft_tensors
        if prefill and groups:
            return groups.prefill_bytes
        reads = self.draft_weight_bytes + self.lookup_bytes * (positions - 1)
        if prefill:
            reads -= 2 * self.profile.shared_output_params
        if self.inactive_expert_bytes and positions > 1:
            # The first token's active set is already included. Each remaining
            # position independently samples top-k experts without replacement.
            # Missing target topology: use the observed active fraction as
            # a conservative all-routed upper bound on distinct expert reads.
            share = self.profile.draft_expert_share or (
                m.moe_active_experts / m.moe_routed_experts
                if 0 < m.moe_active_experts < m.moe_routed_experts
                else self.draft_active_params / self.profile.draft_params
            )
            distinct = self.inactive_expert_bytes * (1 - (1 - share) ** (positions - 1))
            routed = min(
                self.draft_weight_bytes, self.inactive_expert_bytes * share / max(1 - share, 1e-12)
            )
            reads += distinct + (1 - reuse) * max(0.0, (positions - 1) * routed - distinct)
        return reads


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

    A chain approximates trees and blocks when a measured prefix curve
    is unavailable. Alpha may be fitted at this depth or an explicit prior.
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


@lru_cache(maxsize=1024)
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
    profile = m.spec_profile(method)
    if profile is None:
        return None
    # Checked 2026-12-18. vLLM schedules the sampled token alongside the proposed candidates.
    # https://github.com/vllm-project/vllm/blob/5d3e67d5f2f52808c5f42c7b0c4b22bd0c1ad5be/vllm/v1/worker/gpu/model_runner.py#L1616-L1622
    if profile.verify_anchor_positions:
        anchor_note = "The profile already includes the sampled anchor."
    elif m.serving_runtime in ("generic", "vllm"):
        profile = replace(profile, verify_anchor_positions=1)
        anchor_note = (
            "Unspecified runtime assumes the vLLM sampled anchor as a conservative estimate."
            if m.serving_runtime == "generic"
            else "vLLM schedules the sampled anchor alongside the proposed tokens."
        )
    else:
        anchor_note = "No additional anchor assumed. Check the selected runtime's verifier."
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
    inactive = lookup = 0.0
    if m.hybrid_moe and profile.weights_in_target:
        # The checkpoint contains the optional MTP module. Its unique tensors
        # are loaded only for MTP. Embeddings and the output head are shared.
        bpp = m.conversion_bpp(prec)
        resident = m.hybrid_moe.draft.bytes(1, bpp)
        draft_weight_bytes = m.hybrid_moe.draft.bytes(
            1, bpp, m.moe_active_experts / m.moe_routed_experts
        ) + (m.hybrid_moe.vocab_size + 1) * m.hidden_size * (bpp or 2)
        profile = replace(profile, draft_kv_bytes=m.kv_cache_bytes_per_elem(prec))
    elif groups := profile.draft_tensors:
        # Attached draft checkpoints retain their own precision. The bundled
        # 0731 module is already resident in both released four-bit artifacts.
        # Target-only conversion estimates need the module added separately.
        expanded = profile.weights_in_target and m.execution_backend == "expanded"
        size = 2 * profile.draft_params if expanded else profile.exact_weight_bytes
        bundled = profile.weights_in_target and m.quantization_profile(prec) and not expanded
        resident = 0.0 if bundled else size
        inactive_share = (
            1 - (profile.draft_expert_share or m.moe_active_experts / m.moe_routed_experts)
            if groups.routed_params
            else 0
        )
        inactive = (2 * groups.routed_params if expanded else groups.routed_bytes) * inactive_share
        lookup = 2 * groups.lookup_width
        # The target logits projection is reread without allocating a second copy.
        active_params = (
            profile.draft_params
            - groups.routed_params * inactive_share
            - groups.lookup_params
            + groups.shared_head_params
        )
        draft_weight_bytes = (
            size - inactive - 2 * groups.lookup_params + 2 * groups.shared_head_params + lookup
        )
        if expanded:
            profile = replace(
                profile, draft_tensors=replace(groups, prefill_bytes=2 * groups.prefill_params)
            )
    else:
        resident = exact_weight_bytes or legacy_exact_weight_bytes or profile.draft_params * avg_bpp
        if m.execution_backend == "expanded":
            resident = max(resident, 2 * profile.draft_params)
        # Without a tensor inventory use the active/total fraction only for
        # traffic. All experts still occupy memory. Scale the inactive subset
        # with distinct experts across a batch, using the target routing prior.
        routed = dict(profile.routed_bytes_by_precision).get(normalize_precision(prec))
        if routed and m.execution_backend != "expanded":
            inactive = routed * (1 - m.moe_active_experts / m.moe_routed_experts)
        elif (
            not profile.draft_embedding_params
            and 0 < active_params < profile.draft_params
            and m.is_moe
        ):
            inactive = resident * (1 - active_params / profile.draft_params)
        # Copied target embeddings occupy VRAM but only one BF16 row is
        # fetched per token. All catalogued copies match the target width.
        lookup = 2 * m.hidden_size if profile.draft_embedding_params else 0
        draft_weight_bytes = resident - inactive - 2 * profile.draft_embedding_params + lookup
        draft_weight_bytes /= profile.sequential_stages
        inactive /= profile.sequential_stages
        active_params /= profile.sequential_stages
        draft_weight_bytes += 2 * profile.shared_output_params
        active_params += profile.shared_output_params
        if (
            profile.weights_in_target
            and m.quantization_profile(prec)
            and (
                not profile.bundled_precisions
                or normalize_precision(prec) in profile.bundled_precisions
            )
            and m.execution_backend != "expanded"
        ):
            resident = 0.0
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
        inactive_expert_bytes=inactive,
        lookup_bytes=lookup,
        anchor_note=anchor_note,
    )
