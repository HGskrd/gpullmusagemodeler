"""Application strategies."""

from __future__ import annotations

from data import (
    MODELS,
)
from domain.configuration import PlannerState
from domain.revisions import bumps_revision
from engine.inference.speculation import resolve_spec_runtime
from engine.inference.strategies import valid_strategies


@bumps_revision
def set_model_spec(state: PlannerState, model_uid: int, method: str, spec_k: int):
    am = state.find_model(model_uid)
    if am is None:
        return
    method = str(method or "off")
    selected_profile = None
    if method != "off":
        model = MODELS.get(am.model_key)
        if model is None:
            method = "off"
        profiles = getattr(model, "speculative_profiles", ()) or ()
        profile_methods = {getattr(p, "method", "") for p in profiles}
        if method == "ngram":
            # ngram needs no draft weights: available on any plain text model.
            if (
                model is None
                or model.is_asr_model
                or model.is_embedding_model
                or model.is_decision_model
            ):
                method = "off"
        elif method not in profile_methods:
            method = "off"
        else:
            selected_profile = next(
                (p for p in profiles if getattr(p, "method", "") == method), None
            )
    try:
        spec_k = int(spec_k)
    except (TypeError, ValueError):
        spec_k = 0
    supported_ks = tuple(getattr(selected_profile, "supported_ks", ()) or ())
    if spec_k > 0 and supported_ks and spec_k not in supported_ks:
        # Invalid manual depths are rejected instead of being silently snapped
        # to a nearby calibrated k. The UI only offers supported values.
        return
    am.spec_method = method
    am.spec_k = min(max(spec_k, 0), 32) if method != "off" else 0
    if method != "off" and am.gpu_count > 0:
        gp = state.find_gpu(am.gpu_uid)
        # Account for the selected checkpoint, including BF16 expansion and
        # execution support, before reserving any additional drafter weights.
        model = am.model
        candidate = resolve_spec_runtime(
            model, am.spec_method, am.spec_k, state.spec_acceptance, am.prec
        )
        if (
            gp is None
            or candidate is None
            or not valid_strategies(
                model,
                am.gpu_count,
                gp.gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                candidate,
            )
        ):
            # Do not let a drafter selection silently make the deployment
            # disappear. Keep the known-good target-only assignment instead.
            am.spec_method = "off"
            am.spec_k = 0
    return am


@bumps_revision
def set_model_strat(
    state: PlannerState, model_uid: int, tp: int, pp: int, dp: int, phase: str = "decode"
):
    am = state.find_model(model_uid)
    if am is None:
        return

    # Validate the strategy before setting
    if am.gpu_count <= 0:
        return

    gp = state.find_gpu(am.gpu_uid)
    if gp is None:
        return

    model = am.model
    spec = resolve_spec_runtime(model, am.spec_method, am.spec_k, state.spec_acceptance, am.prec)
    valid = valid_strategies(
        model,
        am.gpu_count,
        gp.gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        spec,
    )

    strategy = (tp, pp, dp)
    if strategy not in valid:
        return False

    # Old clients send a single phase. Both phases share the same resident
    # copy, so changing only one would make the deployment disappear.
    if phase in ("prefill", "decode", "both"):
        am.prefill_tp, am.prefill_pp, am.prefill_dp = strategy
        am.tp, am.pp, am.dp = strategy
    return True
