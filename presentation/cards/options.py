"""Presentation cards options."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    GPU,
    PRECISION_SPECS,
    PRECISIONS,
    Model,
)
from domain.efficiency import EfficiencyParams
from engine.inference.communication import communication_breakdown
from engine.inference.execution import gpu_supports_mxfp4, gpu_supports_nvfp4
from engine.inference.parallelism import strategy_label


def _comm_summary(tp: int, pp: int) -> str:
    terms = []
    if tp > 1:
        terms.append("dense TP reductions")
    if pp > 1:
        terms.append("PP stage boundaries")
    return "Comm model: " + " + ".join(terms) if terms else ""


def _comm_alerts(
    model: Model,
    tp: int,
    pp: int,
    dp: int,
    gpu: Optional[GPU],
    avg_seq: float,
    eff: EfficiencyParams,
) -> list[str]:
    if gpu is None:
        return []

    batch_tokens = max(1, min(32, math.ceil(32 / max(dp, 1))))
    comm = communication_breakdown(model, tp, pp, batch_tokens, avg_seq, gpu, eff)
    alerts: list[str] = []
    if comm.tp_cross_node and not model.spark_recipe:
        alerts.append(
            f"{strategy_label(tp, pp, dp)} uses cross-node TP (node size {gpu.node_size}). Prefer TP within a node and scale with PP/DP."
        )
    elif comm.tp_cross_scale_up_domain and not model.spark_recipe:
        alerts.append(
            f"{strategy_label(tp, pp, dp)} exceeds the {gpu.effective_scale_up_domain}-GPU scale-up bridge on {gpu.name}; cross-bridge TP falls back to PCIe."
        )
    if comm.expert_parallel_unmodeled:
        scope = "Multi-node " if comm.ep_advisory else ""
        alerts.append(
            f"{scope}MoE expert dispatch/combine traffic is excluded, so throughput may be optimistic."
        )
    if comm.dcp_advisory:
        alerts.append(
            "Long-context KV sharding can shift real capacity versus this simplified estimate."
        )
    return alerts


def _precision_alerts(prec: str, gpu: Optional[GPU]) -> list[str]:
    if gpu is None:
        return []
    if prec == "nvfp4" and not gpu_supports_nvfp4(gpu):
        return [
            f"NVFP4 is not native on {gpu.name}; compute is discounted for dequant/packing fallback."
        ]
    if prec == "mxfp4" and not gpu_supports_mxfp4(gpu):
        return [
            f"MXFP4 is not native on {gpu.name}; compute is discounted for dequant/packing fallback."
        ]
    return []


def _quantization_profile_alerts(model: Model, prec: str) -> list[str]:
    profile = model.quantization_profile(prec)
    if model.selected_artifact_id.startswith("estimate:") or (
        profile and profile.source_kind == "estimate"
    ):
        return [
            "Estimated conversion. Confirm checkpoint availability, retained weights and loader memory before provisioning."
        ]
    if profile is None:
        return []
    if "lower bound" in profile.storage_evidence:
        return [
            "Converted checkpoint size is a source-size lower bound; extra scale bytes are unmeasured. A marginal VRAM fit is not confirmed."
        ]
    if profile.source_kind == "family":
        return [
            f"{profile.label} uses a family proxy from {profile.source_repo}; exact artifact tensor headers are not pinned yet."
        ]
    return []


def _precision_options(model: Model, selected: str) -> list[dict[str, str | bool]]:
    """Native release format first, followed by strictly smaller choices.

    A larger precision from an imported scenario is kept as a legacy selected
    option so the browser never silently rewrites persisted planner state.
    """
    native = model.native_precision_key
    native_bpp = model.weight_bytes_per_param(native)
    keys = [native]
    keys.extend(
        sorted(
            (
                prec
                for prec in PRECISIONS
                if prec != native
                and (
                    model.quantization_profile(prec) is not None
                    or model.weight_bytes_per_param(prec) < native_bpp - 1e-9
                )
            ),
            key=model.weight_bytes_per_param,
            reverse=True,
        )
    )
    if selected not in keys:
        keys.append(selected)

    options: list[dict[str, str | bool]] = []
    for prec in keys:
        profile = model.quantization_profile(prec)
        is_native = prec == native
        label = (
            f"Native · {model.native_precision_display}"
            if is_native
            else PRECISION_SPECS[prec].label
        )
        if profile is not None and not is_native:
            label += " · artifact"
        elif not is_native:
            label += " · estimated"
        if prec == selected and prec not in (native, *PRECISIONS):
            label += " · legacy"
        description = (
            model.native_precision_description if is_native else PRECISION_SPECS[prec].description
        )
        if profile is not None:
            description += f" Artifact: {profile.source_repo}. {profile.notes}"
        elif not is_native:
            description = "Estimated conversion, not a released artifact. " + description
        options.append(
            {
                "key": prec,
                "label": label,
                "description": description,
                "native": is_native,
            }
        )
    return options
