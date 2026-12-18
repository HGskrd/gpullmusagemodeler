"""Engine inference runtime."""

from __future__ import annotations

from typing import Optional

from data import (
    Model,
)
from engine.inference.constants import SPEC_AUTO_K_PROBE_CONCURRENCY
from engine.inference.decode import optimize_spec_k
from engine.inference.speculation import SpecOptimization, SpecRuntime, resolve_spec_runtime


def required_spec_runtime(state, am, m: Model, prec: str) -> Optional[SpecRuntime]:
    """Minimum drafter allocation when enumerating candidate layouts.

    Native MTP Auto can always fall back to the base checkpoint. Its allocation
    is decided after the layout is known, by the probe in spec_runtime_for.
    """
    if m.hybrid_moe and am.spec_method == "mtp" and am.spec_k == 0:
        return None
    return resolve_spec_runtime(m, am.spec_method, am.spec_k, state.spec_acceptance, prec)


def spec_runtime_for(state, am, m: Model) -> Optional[SpecRuntime]:
    """Resolve an assignment's speculative-decoding config against global state."""
    method = getattr(am, "spec_method", "off")
    spec_k = getattr(am, "spec_k", 0)
    if method not in ("", "off") and spec_k == 0:
        selection = spec_optimization_for(state, am, m)
        # Off participates in Auto selection. Keep the assignment's method and
        # k=0 sentinel untouched so the UI can disclose why Auto chose Off.
        return selection.runtime if selection.beneficial else None
    return resolve_spec_runtime(
        m,
        method,
        spec_k,
        getattr(state, "spec_acceptance", 0.0),
        am.prec,
    )


def spec_optimization_for(state, am, m: Model) -> SpecOptimization:
    """State adapter for callers that need Auto's k, probe, and warning reason."""
    gpu = getattr(am, "gpu_spec", None)
    if gpu is None:
        gp = state.find_gpu(am.gpu_uid) if hasattr(state, "find_gpu") else None
        gpu = gp.gpu if gp is not None else None
    if gpu is None:
        return SpecOptimization(
            None, 0, 1.0, False, "GPU unavailable", SPEC_AUTO_K_PROBE_CONCURRENCY
        )
    return optimize_spec_k(
        m,
        getattr(am, "spec_method", "off"),
        getattr(state, "spec_acceptance", 0.0),
        am.prec,
        am.tp,
        am.pp,
        am.dp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        state.in_dist,
        state.out_dist,
        state.decode_efficiency,
        getattr(state, "spec_probe_concurrency", SPEC_AUTO_K_PROBE_CONCURRENCY),
    )
