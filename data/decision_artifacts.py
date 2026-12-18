"""Published single-forward conversions. Hub metadata and cards reviewed 2026-12-18."""

from dataclasses import replace

from .checkpoints import _artifact_profile
from .specs import QuantizationProfile, QuantizationScheme

CHECKPOINTS: dict[tuple[str, str], QuantizationProfile] = {}
ARTIFACTS: dict[tuple[str, str], QuantizationProfile] = {}

# ModelOpt leaves the embeddings, head and routing gates in BF16. Count the
# entire retained inventory against the rounded 3B active proxy, conservatively.
_mapika_bf16 = 1_043_264_128 / 3_000_000_000
_key, _mapika = _artifact_profile(
    model_key="mapika-decider-35b-a3b",
    precision_key="nvfp4",
    label="ModelOpt NVFP4",
    source_repo="Mapika/decider-35b-a3b-nvfp4",
    source_revision="798555c06e419c4638c9ebd06c78ed8b5e92c868",
    captured_at="2026-12-18",
    total_weight_bytes=20_996_533_456,
    compute_precision_shares={"nvfp4": 1 - _mapika_bf16, "bf16": _mapika_bf16},
    quantized=("Routed and shared experts, attention and DeltaNet projections",),
    retained=("BF16 embeddings, LM head, routers, gates, norms, convolutions and in_proj_a/b",),
    notes=(
        "Indexed tensor bytes, including scales. ModelOpt on Blackwell. Mapika tested "
        "vLLM 0.29 on one B300. Other devices, peak memory and throughput need validation. "
        "The compute estimate charges all retained BF16 weights against 3B active parameters."
    ),
    quant_algo="ModelOpt NVFP4",
    group_size=16,
    kv_cache_format="BF16",
)
CHECKPOINTS[_key] = _mapika


def _d3(
    variant: str,
    revision: str,
    model_file_bytes: int,
    loaded_gb: float,
    measured_on: str,
) -> None:
    """Keep package bytes separate from the publisher's rounded loaded measurements."""
    weight_only = variant.startswith("W4A16")
    fp8 = variant == "FP8"
    # MXFP4 is the compatibility slot for integer artifacts. The scheme
    # determines the display label, and the kernels multiply in BF16.
    precision = "mxfp4" if weight_only else "fp8" if fp8 else "nvfp4"
    scheme: QuantizationScheme | None
    if weight_only:
        scheme = QuantizationScheme(
            "INT4 " + variant.split("-")[1],
            (128,),
            "BF16",
            "INT4" if variant.endswith("AWQ") else "none",
        )
        shares = {"bf16": 1.0}
    else:
        scheme = QuantizationScheme("E4M3", (), "BF16 per output channel") if fp8 else None
        # The Hub reports *logical* converted elements here, not packed
        # storage counts. Use these shares only for uncalibrated linear work.
        fraction = (20_300_431_360 if fp8 else 24_326_963_200) / 26_086_635_760
        shares = {precision: fraction, "bf16": 1 - fraction}
    runtime = (
        f"vLLM Semantic Router reported {loaded_gb:.1f} GB loaded on {measured_on}. "
        "Other GPUs and peak allocation need validation."
    )
    key, profile = _artifact_profile(
        model_key="d3",
        precision_key=precision,
        label=variant,
        source_repo=f"vllm-sr/d3-{variant}",
        source_revision=revision,
        captured_at="2026-12-18",
        total_weight_bytes=model_file_bytes + 5_222_480,
        storage_evidence="Pinned model.safetensors and readout.safetensors file bytes including headers",
        compute_precision_shares=shares,
        quantized=(f"{304 if fp8 else 400} decoder projections in {variant}",),
        retained=(
            "Vision tower, embeddings and FP32 decision readout",
            "DeltaNet input projections" if fp8 else "DeltaNet in_proj_a and in_proj_b",
        ),
        notes=(
            f"{runtime} Requires d3q.load_d3 or vLLM Semantic Router. "
            + (
                "INT4 unpacking to BF16 costs extra time."
                if weight_only
                else "Compute shares approximate the logical parameter mix."
            )
        ),
        quant_algo=variant,
        group_size=128 if weight_only else None if fp8 else 16,
        scheme=scheme,
        kv_cache_format="BF16",
    )
    profile = replace(
        profile,
        runtime_evidence=runtime,
        resident_weight_floor_bytes=round(loaded_gb * 1e9),
    )
    if variant.endswith("-AWQ"):
        ARTIFACTS["d3", profile.artifact_id] = profile
    else:
        CHECKPOINTS[key] = profile


_d3("NVFP4", "95a92cc5c61098c189e9629e52a5eabfe11ed9bf", 17_200_947_288, 17.2, "RTX PRO 6000")
_d3("NVFP4-AWQ", "7617c026d4bcf3e24d75ae448a969cfef067c87a", 17_200_947_288, 17.2, "RTX PRO 6000")
_d3(
    "FP8",
    "8acfecc803504cf201b77c483d1734b409a6a710",
    31_876_638_736,
    31.9,
    "RTX PRO 6000 and MI300X",
)
_d3(
    "W4A16-GPTQ",
    "45bd22cdaccf12943ab9a5ca452748ef37012675",
    16_060_574_928,
    16.4,
    "RTX PRO 6000 and MI300X",
)
_d3("W4A16-AWQ", "43885ebf0f9cb1e82eacdd38fefe09e09f970988", 16_155_656_040, 16.5, "MI300X")
