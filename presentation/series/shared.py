"""Presentation series shared."""

from __future__ import annotations

from typing import Optional

from data import (
    GPU,
    Model,
)
from engine.inference.parallelism import strategy_label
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
    # A previous checkpoint's saved draft choice is dormant while the
    # deployment includes its own uncalibrated companion.
    method = "off" if model.spark_recipe else getattr(am, "spec_method", "off") or "off"
    auto = method != "off" and getattr(am, "spec_k", 0) == 0
    if auto:
        # A series has no single effective depth or speedup. Points disclose both.
        return None, {"spec_method": method, "spec_auto": True, "spec_k": 0}
    runtime = resolve_spec_runtime(
        model, method, getattr(am, "spec_k", 0), getattr(state, "spec_acceptance", 0.0), am.prec
    )
    meta = {
        "spec_method": method,
        "spec_k": runtime.k if runtime is not None else 0,
        "spec_alpha": runtime.alpha if runtime is not None else 0.0,
        "spec_auto": False,
        "spec_speedup": runtime.probe_speedup if runtime is not None else 1.0,
        "spec_beneficial": runtime is not None,
        "spec_probe_concurrency": 0,
        "spec_reason": "",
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
    if recipe := model.spark_recipe:
        spec_suffix = f" · {recipe.runtime} estimate, no draft speedup"
    elif spec_meta is not None:
        method = spec_meta["spec_method"]
        name = STANDALONE_DRAFT_LABELS.get(method, method.upper())
        if method == "off":
            spec_suffix = " · Spec off"
        elif spec_meta["spec_auto"]:
            spec_suffix = f" · {name} Auto per load"
        elif spec_meta["spec_k"]:
            spec_suffix = f" · {name} k={spec_meta['spec_k']} α={spec_meta['spec_alpha']:.0%}"
        else:
            spec_suffix = " · Spec off"
    precision_label = model.weight_precision_display(am.prec, am.prec.upper())
    if model.selected_artifact_id.startswith("estimate:"):
        precision_label += " estimate"
    if include_prefill:
        prefill_label = strategy_label(am.prefill_tp, am.prefill_pp, am.prefill_dp)
        if prefill_label != decode_label:
            return f"{model.name} P {prefill_label} / D {decode_label} {precision_label}{spec_suffix}{panel_suffix}"
    return f"{model.name} {decode_label} {precision_label}{spec_suffix}{panel_suffix}"
