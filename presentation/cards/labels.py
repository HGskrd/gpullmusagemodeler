"""Presentation cards labels."""

from __future__ import annotations

from data import (
    PRECISION_LABELS,
    Model,
    artifact_precision,
)

# ── Short labels for the model row's closed dropdowns ───────────────────────
# The open list keeps the full catalog names; the closed control shows these.


def short_artifact_label(model: Model, option: dict) -> str:
    """'Native · FP8 text + BF16 vision…' -> 'FP8 native'; 'BF16 · estimated conversion' -> 'BF16 est.'."""
    precision = PRECISION_LABELS.get(artifact_precision(model, option["key"]), "")
    precision = model.weight_precision_display(artifact_precision(model, option["key"]), precision)
    key = str(option.get("key", ""))
    if key.startswith("native:"):
        return f"{precision} native".strip()
    profile = model.quantization_profile(artifact_precision(model, key))
    if key.startswith("estimate:") or (
        profile and profile.artifact_id == key and profile.source_kind == "estimate"
    ):
        return f"{precision} est.".strip()
    return precision or str(option.get("label", ""))


STANDALONE_DRAFT_LABELS = {
    "qwen35-4b": "Qwen 4B",
    "qwen35-08b": "Qwen 0.8B",
    "llama32-1b": "Llama 1B",
    "eagle3-nvidia": "E3 NV",
    "eagle3-v3": "E3 v3",
    "dspark": "DSpark",
    "dspark-stable": "DSpark GQA",
    "dflash2": "DFlash 2",
    "mtp-v2": "MTP v2",
    "lilicorr": "LiLiCorr",
    "dfly2": "DFly2",
}


def short_spec_label(label: str, method: str = "") -> str:
    """Speculative-decoding profile label -> a word: 'Gemma 4 assistant MTP' -> 'MTP'."""
    if method in STANDALONE_DRAFT_LABELS:
        return STANDALONE_DRAFT_LABELS[method]
    text = str(label or "")
    for token, short in (
        ("MTP", "MTP"),
        ("EAGLE", "EAGLE-3" if "EAGLE-3" in text else "EAGLE"),
        ("DFlash", "DFlash"),
        ("N-gram", "N-gram"),
        ("Medusa", "Medusa"),
    ):
        if token in text:
            return short
    return text.split(" ")[0] if text else "off"


def short_note(note: str) -> str:
    """One or two words naming a model-row warning; the full text stays in the tooltip."""
    text = str(note or "")
    for needle, short in (
        ("MoE", "MoE"),
        ("spans nodes", "cross-node"),
        ("Speculative", "spec. prior"),
        ("speculative", "spec. prior"),
        ("FP8", "precision"),
        ("FP4", "precision"),
        ("precision", "precision"),
        ("LUT", "estimate"),
    ):
        if needle in text:
            return short
    return "note"


def short_gpu_label(name: str) -> str:
    """'H100 80GB SXM' -> 'H100'; 'RTX PRO 6000 Blackwell Workstation 96GB' -> 'RTX PRO 6000'."""
    words = []
    for word in str(name or "").split():
        if "GB" in word:
            break
        words.append(word)
    return " ".join(words[:3]) or str(name or "")
