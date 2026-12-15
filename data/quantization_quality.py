"""Exploratory frontier sensitivity, separate from the planner's routing quality."""

from statistics import median

from .elo import fit
from .model_class import Model

# Paired GPQA Diamond percentages, checked 2026-12-13. Each revision is
# the artifact's Hugging Face model card. See docs/elo-methods.md.
PAIRS = {
    "hf:reflection/Beam-1.0-501B-A23B-FP8@077872da1757aa43e0330ab924b834825c54ecbc": (
        "fp8",
        90.6,
        90.3,
    ),
    "hf:reflection/Beam-1.0-501B-A23B-NVFP4@3bd1dccf13c8f7aa3d6732c5aaa48ba107a2c086": (
        "nvfp4",
        90.6,
        89.3,
    ),
    "hf:nvidia/Gemma-4-26B-A4B-NVFP4@a19cfe00be84568a6867111c9a68c9c44fdcffe6": (
        "nvfp4",
        80.30,
        79.90,
    ),
    "hf:nvidia/Gemma-4-31B-IT-NVFP4@e5ef03afa233c35cb000323ff098d4291e1dd07c": (
        "nvfp4",
        85.80,
        85.35,
    ),
    "hf:nvidia/Muse-Glimmer-30B-NVFP4@47818374517751c48c55cde2621594926b1888b6": (
        "nvfp4",
        83.81,
        83.02,
    ),
    "hf:nvidia/Qwen3.8-27B-NVFP4@dbb8f445b3145f8a4c18ddc769f032d57d32867c": ("nvfp4", 88.92, 88.01),
    "hf:nvidia/Qwen3.8-27B-NVFP4-QAD@cd46ab575a5a687f0bc3e54251016fc2cc1a6aef": (
        "nvfp4",
        88.19,
        87.94,
    ),
    "hf:nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@ae1368329b1fc76b71534c5d04b87b35d9cc6e15": (
        "nvfp4",
        89.52,
        89.90,
    ),
    "hf:nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4@cc84af2fe71647d87f4486c064f320e1e7535243": (
        "nvfp4",
        75.44,
        75.57,
    ),
    "hf:EmbeddedLLM/Inkling-Small-MXFP4@06b2c86cbd876383c10f02b306f0a6edac58dd41": (
        "mxfp4",
        89.19,
        87.98,
    ),
}
# Original Kimi K3 is already low precision. Its paired change is only
# applicable to that checkpoint, outside the BF16 transfer pool.
KIMI_NVFP4 = "hf:nvidia/Kimi-K3-NVFP4@b2428a0b83a8b712ff2e1a8448a103d4175341f1"


def quantization_loss(model: Model, option: dict) -> dict:
    key = option["key"]
    prec = option["precision"]
    if option["native"]:
        return dict(elo=0, aa=0, basis="Native reference")
    if key == KIMI_NVFP4:
        gap = 93.21 - 92.77
        basis = "Paired with original Kimi K3"
    elif key in PAIRS:
        _, before, after = PAIRS[key]
        gap = before - after
        basis = "Paired checkpoint"
    elif (
        model.native_precision_key == "bf16"
        and "BF16" in model.native_precision_display.upper()
        and prec != "bf16"
    ):
        gaps = [a - b for fmt, a, b in PAIRS.values() if fmt == prec]
        if not gaps:
            return dict(elo=None, aa=None, basis="No comparable format pair")
        gap = median(gaps)
        basis = f"{prec.upper()} proxy ({len(gaps)} {'pair' if len(gaps) == 1 else 'pairs'})"
    else:
        return dict(elo=None, aa=None, basis="No comparable conversion pair")
    # Cross-model regression slopes are a sensitivity proxy, not a causal
    # estimate. Small measured gains do not imply a quantization bonus.
    gap = max(0.0, gap)

    def loss(aa: bool) -> float | None:
        line = fit("gpqa", aa=aa, prior=True)
        return round(gap * line[0], 1) if line else None

    elo = loss(False)
    if model.key in {"nemotron35-super-vl", "nemotron35-lightning"}:
        # Published Arena ratings already refer to NVFP4.
        elo = 0.0 if prec == "nvfp4" else None
    return dict(elo=elo, aa=loss(True), basis=f"{basis} · GPQA loss {gap:.2f} pp")
