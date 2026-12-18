"""Presentation series shared."""

from __future__ import annotations

from typing import Optional

from data import (
    GPU,
    Model,
)
from engine.inference.parallelism import strategy_label
from engine.inference.runtime import spec_optimization_for
from engine.inference.speculation import SpecRuntime, resolve_spec_runtime
from presentation.cards.labels import STANDALONE_DRAFT_LABELS


def _style(model: Model, is_b: bool) -> dict:
    """Shared line-series style; builders override only genuine chart differences."""
    return {
        "borderColor": model.color,
        "backgroundColor": model.color + "12",
        "borderWidth": 1.5 if is_b else 2,
        "borderDash": [5, 3] if is_b else [],
        "fill": False,
        "tension": 0.3,
        "pointRadius": 2.5,
        "spanGaps": False,
    }


def _hardware_label(am, gpu: GPU) -> str:
    """Compact hardware disclosure shared by chart tooltips."""
    return f"{am.gpu_count}× {gpu.name}"


def _fleet_hardware_label(deployed: list[tuple]) -> str:
    """Summarize the hardware behind aggregate processing series."""
    hardware: dict[str, int] = {}
    for am, gpu in deployed:
        if am.model.is_decision_model or getattr(am.model, "embedding_profile", None) is not None:
            continue
        hardware[gpu.name] = hardware.get(gpu.name, 0) + am.gpu_count
    return " + ".join(f"{count}× {name}" for name, count in hardware.items())


def _spec_chart_selection(state, am, model: Model) -> tuple[Optional[SpecRuntime], dict]:
    method = getattr(am, "spec_method", "off") or "off"
    auto = method != "off" and getattr(am, "spec_k", 0) == 0
    selection = spec_optimization_for(state, am, model) if auto else None
    runtime = (
        selection.runtime
        if selection is not None and selection.beneficial
        else None
        if selection is not None
        else resolve_spec_runtime(
            model,
            method,
            getattr(am, "spec_k", 0),
            getattr(state, "spec_acceptance", 0.0),
            am.prec,
        )
    )
    disclosed_runtime = selection.runtime if selection is not None else runtime
    meta = {
        "spec_method": method,
        "spec_k": disclosed_runtime.k if disclosed_runtime is not None else 0,
        "spec_alpha": disclosed_runtime.alpha if disclosed_runtime is not None else 0.0,
        "spec_auto": auto,
        "spec_speedup": selection.speedup
        if selection is not None
        else (disclosed_runtime.probe_speedup if disclosed_runtime is not None else 1.0),
        "spec_beneficial": selection.beneficial if selection is not None else runtime is not None,
        "spec_probe_concurrency": selection.probe_concurrency if selection is not None else 0,
        "spec_reason": selection.reason if selection is not None else "",
    }
    return runtime, meta


def _label(
    am,
    model: Model,
    panel_suffix: str = "",
    include_prefill: bool = False,
    spec_meta: Optional[dict] = None,
) -> str:
    decode_label = strategy_label(am.tp, am.pp, am.dp)
    spec_suffix = ""
    if spec_meta is not None:
        method = spec_meta["spec_method"]
        name = STANDALONE_DRAFT_LABELS.get(method, method.upper())
        if method == "off":
            spec_suffix = " · Spec off"
        elif spec_meta["spec_beneficial"]:
            auto = " Auto→" if spec_meta["spec_auto"] else " "
            spec_suffix = f" · {name}{auto}k={spec_meta['spec_k']} α={spec_meta['spec_alpha']:.0%}"
        else:
            candidate = (
                f"best k={spec_meta['spec_k']}"
                if spec_meta["spec_k"] > 0
                else "no feasible candidate"
            )
            spec_suffix = (
                f" · Spec off (Auto {name} @{spec_meta['spec_probe_concurrency']}, {candidate})"
            )
    precision_label = model.weight_precision_display(am.prec, am.prec.upper())
    if include_prefill:
        prefill_label = strategy_label(am.prefill_tp, am.prefill_pp, am.prefill_dp)
        if prefill_label != decode_label:
            return f"{model.name} P {prefill_label} / D {decode_label} {precision_label}{spec_suffix}{panel_suffix}"
    return f"{model.name} {decode_label} {precision_label}{spec_suffix}{panel_suffix}"
