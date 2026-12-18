"""Speech deployment evidence reviewed 2026-12-18. All sizes are bytes.

A file or tensor inventory establishes storage. Resident sizes for packed
formats assume a compatible loader and exclude transient buffers.
"""

from dataclasses import replace

from .checkpoints import MODEL_QUANTIZATION_PROFILES, _artifact_profile, _nvfp4_profile
from .model_class import Model
from .specs import QuantizationProfile, QuantizationScheme

CAPTURED = "2026-12-18"
TRANSCRIBE = "nvidia-nemotron-3.5-transcribe-30b-a4b"
NEMO_GUIDE = (
    "https://github.com/NVIDIA/NeMo-Speech.cpp/blob/"
    "536b17a41bef62d2a67a40ed3df61df26a4389fe/docs/salm/configuration.md#gpu-memory"
)
NEMO_DECODER_BYTES = 20_352_805_856
NEMO_ENCODER_BYTES = 1_670_410_080
NEMO_POOL = 32_768
NEMO_SEQUENCES = 4
NEMO_MAX_SECONDS = 29 * 60

# GGUF directory: each routed IQ4_NL up/down pair contains two 2688×1856×128
# matrices at 18 bytes per 32 weights. n_cpu_moe counts decoder blocks, NOT
# MoE layers. Block 52 contains the additional NextN pair. Do not extrapolate
# CPU speed or GPU fit from the number of expert bytes alone.
_EXPERT_PAIR = 2 * 2688 * 1856 * 128 * 18 // 32
NEMO_ROUTED_BYTES = 23 * _EXPERT_PAIR  # Main decoder only, excluding NextN
# GPU GB -> (n_cpu_moe, bytes of routed expert tensors placed on the host)
NEMO_OFFLOAD = {
    8: (53, 24 * _EXPERT_PAIR),
    12: (40, 17 * _EXPERT_PAIR),
    16: (28, 12 * _EXPERT_PAIR),
}


def nemo_memory_hint(gpu_gb: float) -> str:
    """Published single-GPU settings, independent of the scenario's own cap."""
    if gpu_gb in NEMO_OFFLOAD:
        blocks, host = NEMO_OFFLOAD[int(gpu_gb)]
        return (
            f"NeMo-Speech.cpp {gpu_gb:g} GB example requires CPU expert offload "
            f"(n_cpu_moe {blocks}, {host / 1e9:.3f} GB of routed weights in host RAM). "
            "One sequence, 32,768 pooled tokens, 29 min, n_batch 512, encoder_max_batch 1, "
            "encoder_ahead_seconds 600. CPU speed, host capacity and peak VRAM are unverified. "
            "The GPU-only estimate excludes offload."
        )
    return (
        "NeMo-Speech.cpp IQ4_NL + F16 encoder. RTX 3090/4090 example uses 4 sequences "
        "sharing 32,768 tokens (4 × 8,192), 29 min maximum, MTP off, n_batch 1024 and "
        "encoder_max_batch 4. The 22.023 GB files alone exceed 90% of 24 GB (21.6 GB). "
        "Allow extra room for runtime, cache and encoder buffers."
    )


_, NEMO_IQ4 = _artifact_profile(
    model_key=TRANSCRIBE,
    precision_key="mxfp4",  # Compatibility slot. IQ4_NL is integer weight-only.
    label="GGUF IQ4_NL + F16 encoder",
    source_repo="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF",
    source_revision="cbd72f20b96fab06e8106dba70408210fd789794",
    captured_at=CAPTURED,
    total_weight_bytes=NEMO_DECODER_BYTES + NEMO_ENCODER_BYTES,
    compute_precision_shares={"bf16": 1.0},
    quantized=("IQ4_NL routed experts", "Q8_0 attention, Mamba and shared experts"),
    retained=("F16 audio encoder, speaker branch and timestamp head", "BF16 embeddings and output"),
    quant_algo="GGML IQ4_NL + Q8_0",
    container="gguf",
    kv_cache_format="BF16",
    scheme=QuantizationScheme("IQ4_NL", (32,), "F16"),
    storage_evidence="published GGUF file sizes including metadata as a proxy for GPU weight",
    notes=nemo_memory_hint(24)
    + " The 8/12/16 GB examples require CPU offload (n_cpu_moe 53/40/28). "
    + NEMO_GUIDE,
)


def with_speech_recipe(model: Model, prec: str) -> Model:
    """Apply the bounded NeMo-Speech.cpp configuration to this artifact alone."""
    p = model.realtime_profile
    if (
        not p
        or model.key != TRANSCRIBE
        or p.single_device
        or model.quantization_profile(prec) is not NEMO_IQ4
    ):
        return model
    note = (
        nemo_memory_hint(24)
        + " Estimate for a 30 s clip at 12.5 audio and up to 6 transcript tokens/s. "
        "KV uses a 16-bit proxy and Mamba state uses FP32. WER is a BF16 reference. " + NEMO_GUIDE
    )
    return replace(
        model,
        architecture_note=note,
        max_context_tokens=NEMO_POOL,
        realtime_profile=replace(
            p,
            single_device=True,
            tokens_per_second=6,
            state_tokens=555,
            source=NEMO_GUIDE,
            note=note,
        ),
    )


def _jais(awq: bool) -> QuantizationProfile:
    # IFM quantizes 3,774,873,600 text linear weights. Share of parameters
    # proxies compute mix only. The encoder and projector execute in BF16.
    fraction = 3_774_873_600 / 5_717_988_224
    _, profile = _artifact_profile(
        model_key="jais-asr",
        precision_key="nvfp4" if awq else "fp8",
        label="IFM W4A16 AWQ" if awq else "IFM FP8",
        source_repo="IFM/Jais-ASR-W4A16-AWQ" if awq else "IFM/Jais-ASR-FP8",
        source_revision="31b942fd9bd6278635acc19c57393f9442d22252"
        if awq
        else "72b5b09052555f051d5e5fcdc26cfe94ae19128a",
        captured_at=CAPTURED,
        total_weight_bytes=5_832_824_712 if awq else 7_661_705_888,
        compute_precision_shares={"bf16": 1.0} if awq else {"fp8": fraction, "bf16": 1 - fraction},
        quantized=("Text decoder linears only",),
        retained=("BF16 audio encoder, projector, embeddings and lm_head",),
        quant_algo="compressed-tensors AWQ W4A16" if awq else "compressed-tensors dynamic FP8",
        kv_cache_format="BF16",
        group_size=128,
        scheme=QuantizationScheme("INT4 AWQ", (128,), "BF16")
        if awq
        else QuantizationScheme("E4M3", (128, 128), "block scale"),
        storage_evidence="published model.safetensors file size including metadata as a proxy for GPU weight",
        notes="IFM vLLM plugin for compressed execution. The audio encoder, projector and "
        f"lm_head stay BF16. IFM Arabic six-set macro WER {24.02 if awq else 22.91}%. "
        "Check kernel support and peak memory. A dequantizing loader may need BF16 expansion.",
    )
    return profile


JAIS_FP8 = _jais(False)
JAIS_AWQ = _jais(True)
JAIS_WER = {JAIS_FP8.artifact_id: 22.91, JAIS_AWQ.artifact_id: 24.02}

_, _INKLING_SMALL = _nvfp4_profile(
    model_key="inkling-small-preview",
    source_repo="thinkingmachines/Inkling-Small-NVFP4",
    source_revision="b6a99534467840620d411e4cd4ad5819b2610d9c",
    captured_at=CAPTURED,
    source_downloads=0,
    storage_format_counts={
        "I64": 234,
        "F32": 30_248,
        "BF16": 14_700_842_072,
        "F8_E4M3": 15_703_474_176,
        "U8": 125_627_793_408,
    },
    compute_precision_shares={"nvfp4": 0.82, "fp8": 0.10, "bf16": 0.08},
    quantized=("Packed NVFP4 experts and FP8 scales",),
    retained=("Multimodal inputs including audio",),
    notes="170,733,074,592 indexed tensor bytes. Compute shares transferred from Inkling. "
    "Confirm audio support, kernel availability and peak memory on the selected runtime.",
)

CHECKPOINTS = {
    (TRANSCRIBE, "mxfp4"): NEMO_IQ4,
    ("jais-asr", "fp8"): JAIS_FP8,
    ("jais-asr", "nvfp4"): JAIS_AWQ,
    ("inkling-small-preview", "nvfp4"): _INKLING_SMALL,
    ("inkling-small-asr", "nvfp4"): _INKLING_SMALL,
    ("inkling-asr", "nvfp4"): MODEL_QUANTIZATION_PROFILES[("inkling", "nvfp4")],
}
