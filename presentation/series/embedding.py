"""Presentation series embedding."""

from __future__ import annotations

import math
from typing import Optional

from data import (
    EMBEDDING_DECONTAMINATED_BEIR_SOURCES,
    EMBEDDING_DOC_BUCKETS,
    EMBEDDING_QUALITY_PLACEHOLDER,
    EMBEDDING_QUALITY_SOURCES,
    PUBLISHED_EMBEDDING_DECONTAMINATED_BEIR,
    PUBLISHED_EMBEDDING_QUALITY,
)
from data.release_quality_202610 import RELEASE_EMBEDDING_METRICS
from engine.inference.constants import EMBEDDING_BATCH_SIZES
from engine.inference.embedding import (
    compute_embedding_distribution,
    embedding_doc_stats,
    embedding_length_options,
)
from engine.inference.sweeps import embedding_doc_dist_for_state, iter_resolved_models
from presentation.series.shared import _hardware_label, _label, _style


def chart_embedding_quality(state, panel_suffix: str = "") -> list[dict]:
    """Peak docs/s vs published retrieval quality, one dot per embedding model.

    Each model emits a single point — x = peak docs/s (max over the standard
    batch sweep at the current workload distribution), y = decontaminated BEIR
    quality when sourced, otherwise the existing catalog quality fallback in
    [0, 1]. Bytes-per-doc and vec/s are attached to the point so the front-end
    can encode storage cost via dot size and surface multi-vector blowup in the
    tooltip.
    """
    datasets = []
    is_b = panel_suffix != ""
    doc_dist = embedding_doc_dist_for_state(state)

    for am, gpu in iter_resolved_models(state):
        model = am.model
        profile = getattr(model, "embedding_profile", None)
        if profile is None:
            continue
        fallback_quality = PUBLISHED_EMBEDDING_QUALITY.get(model.key)
        if fallback_quality is None:
            continue

        stats = embedding_doc_stats(
            model,
            doc_dist,
            EMBEDDING_DOC_BUCKETS,
            am.prec,
            **embedding_length_options(state),
        )

        best = None
        for bs in EMBEDDING_BATCH_SIZES:
            result = compute_embedding_distribution(
                model,
                (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                bs,
                doc_dist,
                EMBEDDING_DOC_BUCKETS,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefill_efficiency,
                **embedding_length_options(state),
            )
            if result is None:
                continue
            if best is None or result.rps > best.rps:
                best = result
                best_bs = bs
        if best is None:
            continue

        is_placeholder = model.key in EMBEDDING_QUALITY_PLACEHOLDER
        decontaminated_beir = PUBLISHED_EMBEDDING_DECONTAMINATED_BEIR.get(model.key)
        uses_decontaminated_beir = decontaminated_beir is not None
        quality = decontaminated_beir if uses_decontaminated_beir else fallback_quality
        bytes_per_doc = stats.mean_output_bytes_per_input
        point = {
            "x": best.rps,
            "y": quality,
            "docs_per_second": best.rps,
            "tokens_per_second": best.tps,
            "vectors_per_second": best.vectors_per_second,
            "vectors_per_input": best.vectors_per_input,
            "output_mb_s": best.output_mb_s,
            "bytes_per_doc": bytes_per_doc,
            "seq_len": best.seq_len,
            "peak_batch": best_bs,
            "max_batch": best.max_batch,
            "mode": profile.mode_label,
            "quality": quality,
            "quality_metric": (
                "Decontaminated BEIR nDCG@10"
                if uses_decontaminated_beir
                else RELEASE_EMBEDDING_METRICS.get(model.key, {}).get(
                    "metric", "Published retrieval nDCG@10 fallback"
                )
            ),
            "source": (
                EMBEDDING_DECONTAMINATED_BEIR_SOURCES.get(model.key, "")
                if uses_decontaminated_beir
                else EMBEDDING_QUALITY_SOURCES.get(model.key, "")
            ),
            "published_quality": fallback_quality,
            "published_quality_source": EMBEDDING_QUALITY_SOURCES.get(model.key, ""),
            "decontaminated_beir_quality": decontaminated_beir,
            "decontaminated_beir_source": EMBEDDING_DECONTAMINATED_BEIR_SOURCES.get(model.key, ""),
            "uses_decontaminated_beir": uses_decontaminated_beir,
            "placeholder": is_placeholder,
        }

        datasets.append(
            {
                "label": _label(am, model, panel_suffix, include_prefill=True),
                "hardware": _hardware_label(am, gpu),
                "data": [point],
                **_style(model, is_b),
                "backgroundColor": (model.color + "12") if is_placeholder else (model.color + "AA"),
                "showLine": False,
                "tension": 0,
                "pointRadius": 5,
                "_isEmbeddingQuality": True,
                "_placeholder": is_placeholder,
            }
        )
    return datasets


def chart_embedding_throughput(
    state, batch_sizes: Optional[list[int]] = None, panel_suffix: str = ""
) -> list[dict]:
    datasets = []
    is_b = panel_suffix != ""
    batch_sizes = batch_sizes or EMBEDDING_BATCH_SIZES
    doc_dist = embedding_doc_dist_for_state(state)

    for am, gpu in iter_resolved_models(state):
        model = am.model
        profile = getattr(model, "embedding_profile", None)
        if profile is None:
            continue

        stats = embedding_doc_stats(
            model,
            doc_dist,
            EMBEDDING_DOC_BUCKETS,
            am.prec,
            **embedding_length_options(state),
        )
        pts = []
        for bs in batch_sizes:
            result = compute_embedding_distribution(
                model,
                (am.prefill_tp, am.prefill_pp, am.prefill_dp),
                bs,
                doc_dist,
                EMBEDDING_DOC_BUCKETS,
                gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefill_efficiency,
                **embedding_length_options(state),
            )
            if result is None:
                pts.append(
                    {
                        "x": bs,
                        "y": None,
                        "seq_len": round(stats.mean_seq_len),
                        "p50_seq_len": stats.p50_seq_len,
                        "p90_seq_len": stats.p90_seq_len,
                        "p99_seq_len": stats.p99_seq_len,
                        "mode": profile.mode_label,
                        "max_batch": 0,
                    }
                )
                continue
            pts.append(
                {
                    "x": bs,
                    "y": result.rps,
                    "rps": result.rps,
                    "tps": result.tps,
                    "vectors_per_second": result.vectors_per_second,
                    "vectors_per_input": result.vectors_per_input,
                    "output_mb_s": result.output_mb_s,
                    "seq_len": result.seq_len,
                    "p50_seq_len": result.p50_seq_len,
                    "p90_seq_len": result.p90_seq_len,
                    "p99_seq_len": result.p99_seq_len,
                    "mode": profile.mode_label,
                    "max_batch": result.max_batch,
                }
            )

        datasets.append(
            {
                "label": _label(am, model, panel_suffix, include_prefill=True),
                "hardware": _hardware_label(am, gpu),
                "data": pts,
                **_style(model, is_b),
                "_isEmbedding": True,
            }
        )
    return datasets


def embedding_quality_axis_range(
    datasets: list[dict], margin_ratio: float = 0.08, min_margin: float = 0.01
) -> dict[str, float]:
    values: list[float] = []
    for dataset in datasets:
        for point in dataset.get("data", []):
            quality = point.get("quality", point.get("y"))
            if isinstance(quality, (int, float)) and math.isfinite(float(quality)):
                values.append(float(quality))

    if not values:
        return {"y_min": 0.0, "y_max": 1.0}

    lo = min(values)
    hi = max(values)
    span = hi - lo
    margin = max(span * max(margin_ratio, 0.0), max(min_margin, 0.0))
    if span <= 1e-9:
        margin = max(margin, 0.02)

    return {
        "y_min": round(max(0.0, lo - margin), 4),
        "y_max": round(min(1.0, hi + margin), 4),
    }
