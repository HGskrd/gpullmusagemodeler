"""Presentation series speech."""

from __future__ import annotations

from typing import Optional, cast

from data import (
    ASR_WER_LANGUAGE_LABELS,
    ASR_WER_LANGUAGE_SOURCES,
    ASR_WER_LANGUAGES,
    ASR_WER_PLACEHOLDER,
    PUBLISHED_ASR_WER,
)
from data.asr_artifacts import JAIS_WER, NEMO_IQ4
from engine.inference.constants import REALTIME_USER_SWEEP
from engine.inference.speech import compute_realtime_capacity, compute_realtime_max_users
from engine.inference.sweeps import iter_resolved_models
from presentation.series.shared import _hardware_label, _label, _style


def chart_realtime_capacity(
    state, batch_sizes: Optional[list[int]] = None, panel_suffix: str = ""
) -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""
    batch_sizes = batch_sizes or REALTIME_USER_SWEEP

    for am, gpu in iter_resolved_models(state):
        model = am.model
        profile = getattr(model, "realtime_profile", None)
        if profile is None:
            continue

        max_users = compute_realtime_max_users(
            model,
            (am.tp, am.pp, am.dp),
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.decode_efficiency,
        )
        pts = []
        for users in batch_sizes:
            result = compute_realtime_capacity(
                model,
                (am.tp, am.pp, am.dp),
                users,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.decode_efficiency,
            )
            if result is None:
                pts.append(
                    {
                        "x": users,
                        "y": None,
                        "users": users,
                        "max_users": max_users,
                        "required_tps": profile.tokens_per_second,
                        "target_delay_ms": profile.target_delay_ms,
                    }
                )
                continue

            pts.append(
                {
                    "x": users,
                    "y": result.realtime_factor,
                    "users": users,
                    "max_users": max_users,
                    "per_user_tps": result.per_user_tps,
                    "required_tps": result.required_tps,
                    "total_tps": result.total_tps,
                    "step_ms": result.step_ms,
                    "chunk_latency_ms": result.chunk_latency_ms,
                    "pipeline_interval_ms": result.pipeline_interval_ms,
                    "reference_streams": result.reference_streams,
                    "max_slots": result.max_slots,
                    "target_delay_ms": profile.target_delay_ms,
                }
            )
        if pts:
            datasets.append(
                {
                    "label": _label(am, model, panel_suffix),
                    "hardware": _hardware_label(am, gpu),
                    "data": pts,
                    **_style(model, is_b),
                    "_isRealtime": True,
                }
            )
    return datasets


def chart_asr_quality(state, panel_suffix: str = "") -> list[dict]:
    """Max realtime streams vs published WER, one dot per benchmark/language.

    Concurrency is benchmark-independent in the capacity model, so every dot
    for a given deployment sits at the same height. Use artifact-specific
    measurements where available and identify transferred BF16 results.
    """
    datasets = []
    is_b = panel_suffix != ""

    for am, gpu in iter_resolved_models(state):
        model = am.model
        profile = getattr(model, "realtime_profile", None)
        if profile is None:
            continue
        wer_by_language = PUBLISHED_ASR_WER.get(model.key)
        if not wer_by_language:
            continue

        max_users = compute_realtime_max_users(
            model,
            (am.tp, am.pp, am.dp),
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.decode_efficiency,
        )
        if max_users <= 0:
            continue

        is_placeholder = model.key in ASR_WER_PLACEHOLDER
        pts = []
        sources = ASR_WER_LANGUAGE_SOURCES.get(model.key, {})
        artifact = model.quantization_profile(am.prec)
        if artifact and artifact.artifact_id in JAIS_WER:
            wer_by_language = {"ar_ifm_macro": JAIS_WER[artifact.artifact_id]}
            sources = {
                "ar_ifm_macro": f"https://huggingface.co/{artifact.source_repo}/blob/"
                f"{artifact.source_revision}/README.md#quantized-configurations — "
                f"{artifact.label}, IFM six-set macro-average."
            }
        if artifact is NEMO_IQ4:
            sources = {
                key: f"BF16 reference only. IQ4_NL WER is unverified. {source}"
                for key, source in sources.items()
            }
        for language in ASR_WER_LANGUAGES:
            wer = wer_by_language.get(language)
            if wer is None:
                continue
            pts.append(
                {
                    "x": wer,
                    "y": max_users,
                    "language": ASR_WER_LANGUAGE_LABELS.get(language, language)
                    + (" · BF16 reference" if artifact is NEMO_IQ4 else ""),
                    "source": sources.get(language, ""),
                    "wer": wer,
                    "max_users": max_users,
                    "placeholder": is_placeholder,
                    "asr_mode": "streaming"
                    if getattr(profile, "streaming", True)
                    else "non-streaming",
                }
            )
        if not pts:
            continue
        pts.sort(key=lambda p: cast(float, p["x"]))

        datasets.append(
            {
                "label": _label(am, model, panel_suffix),
                "hardware": _hardware_label(am, gpu),
                "data": pts,
                **_style(model, is_b),
                "backgroundColor": (model.color + "12") if is_placeholder else (model.color + "AA"),
                "showLine": True,
                "tension": 0,
                "pointRadius": 5,
                "_isAsrQuality": True,
                "_placeholder": is_placeholder,
                "_asrStreaming": bool(getattr(profile, "streaming", True)),
                "_modelKey": model.key,
                "_assignmentUid": am.uid,
                "_seriesId": f"asrquality:{'b' if is_b else 'a'}:{am.uid}:{model.key}",
            }
        )
    return datasets
