"""Single-device deployments and conditional setup references, reviewed 2026-12-18.

Only the resident paths enter the artifact index. A file-backed table or
expert cache needs an I/O and page-residency model before we can price it.
"""

from dataclasses import dataclass, replace

from .hardware import GPU
from .specs import QuantizationProfile, QuantizationScheme

_REVIEWED = "2026-12-18"
_RTX = ("RTXPRO6000_BW_WS", "RTXPRO6000_BSE")
_SPARK = "DGX_SPARK"
_MAC_128 = ("MAC_STUDIO_M4_MAX", "MAC_STUDIO_M5_MAX")
_MACS = (
    *_MAC_128,
    "MAC_STUDIO_M3_ULTRA",
    "MAC_STUDIO_M3_ULTRA_256",
    "MAC_STUDIO_M5_ULTRA",
    "MAC_STUDIO_M5_ULTRA_256",
)


@dataclass(frozen=True)
class LocalRecipe:
    profile: QuantizationProfile
    source: str
    devices: tuple[str, ...]
    runtime: str
    context: int
    streams: int = 1
    pool_tokens: int = 0  # Additional ceiling, never a promise of available memory.
    repacked_bytes: int = 0
    full_window_cache: bool = False
    version: str = ""
    vendors: tuple[str, ...] = ()
    native_nvfp4: bool = False

    @property
    def description(self) -> str:
        return self.profile.notes

    def supports_device(self, gpu: GPU) -> bool:
        if self.vendors:
            return gpu.vendor in self.vendors and (not self.native_nvfp4 or bool(gpu.fp4))
        if gpu.key not in self.devices:
            return False
        if gpu.key in _RTX:
            host = self.profile.host_weight_bytes_override or 0
            return gpu.mem >= 96e9 and (
                gpu.system_memory_gb is None or gpu.system_memory_gb * 1e9 >= host
            )
        return gpu.mem >= 128e9 and gpu.node_size == 1


_QWEN_REPO = "nvidia/Qwen3.8-Flash-Next-FP4-Local"
_QWEN_REVISION = "3c1a551a78413644741ed0057952b51e4d9df940"
_QWEN_SOURCE = f"https://huggingface.co/{_QWEN_REPO}/blob/{_QWEN_REVISION}/README.md"
# Shards 15–21: 128 tables (2,500,012 rows, 160 NVFP4 values plus
# ten E4M3 scale bytes per row) and one FP32 global scale.
QWEN_PLE_PARAMS = 128 * 2_500_012 * 160
QWEN_PLE_BYTES = QWEN_PLE_PARAMS * 9 // 16 + 4
# Across shards 1–15 the 73,728 routed matrices have CSF fixed and
# exception tensors. Budget one unpacked E4M3 scale per 16 weights for
# serving, replacing the lossless on-disk encoding. Loader peak unknown.
_QWEN_SCALE_EXPANSION = 48 * 512 * 3 * 2560 * 640 // 16 - 3_869_245_440 - 96_665_896
_QWEN_ACTIVE_ROUTED_SHARE = 48 * 10 * 3 * 2560 * 640 / 6e9
_QWEN = QuantizationProfile(
    precision_key="nvfp4",
    label="FP4-Local · RTX · CPU PLE",
    source_repo=_QWEN_REPO,
    source_revision=_QWEN_REVISION,
    source_url=_QWEN_SOURCE,
    source_downloads=0,
    captured_at=_REVIEWED,
    source_kind="exact",
    quant_algo="ModelOpt mixed NVFP4 QAD / MXFP8",
    kv_cache_format="FP8",
    kv_cache_bytes_per_elem=1,
    group_size=16,
    storage_format_counts={},
    total_weight_bytes_override=102_138_950_916,
    host_weight_bytes_override=QWEN_PLE_BYTES,
    compute_precision_shares={"bf16": 1.0},
    active_weight_bytes_per_param_override=_QWEN_ACTIVE_ROUTED_SHARE * 9 / 16
    + (1 - _QWEN_ACTIVE_ROUTED_SHARE) * 2,
    quantized=("NVFP4 routed experts and N-gram table", "selected MXFP8 projections"),
    retained=("BF16 and FP32 norms", "bundled vision and MTP weights"),
    storage_evidence="Indexed tensor bytes including PLE and compressed CSF scales",
    active_traffic_evidence="Top-10 NVFP4 experts with unpacked scales, other active weights at BF16",
    compute_evidence="estimated BF16 equivalent for mixed b12x kernels, no native FP4 peak",
    runtime_evidence="NVIDIA's patched vLLM recipe with ModelOpt mixed and b12x kernels",
    notes=(
        "One RTX PRO 6000 Blackwell 96 GB. Requires ghcr.io/local-inference-lab/vllm:release-10152026 "
        "with instanttensor, CSF support and VLLM_PLE_CPU_OFFLOAD=1. Allow 28.8 GB host RAM "
        "per copy plus loader workspace. The reported 850K FP8 positions are shared by up to "
        "16 sequences at 97.5% utilization. The selected memory cap may allow fewer. "
        "262,144 tokens per sequence. Host lookup latency and MTP speedup are excluded."
    ),
)
QWEN_RTX = LocalRecipe(
    _QWEN,
    _QWEN_SOURCE,
    _RTX,
    "vLLM",
    262_144,
    streams=16,
    pool_tokens=850_000,
    repacked_bytes=_QWEN_SCALE_EXPANSION,
    version="release-10152026",
)
QWEN_SPARK = LocalRecipe(
    replace(
        _QWEN,
        artifact_variant="spark-resident",
        label="FP4-Local · Spark · resident PLE",
        host_weight_bytes_override=0,
        notes=(
            "One DGX Spark with eugr/spark-vllm-b12x and the b12x loader for CSF scales. "
            "Includes all 28.8 GB of PLE in unified memory. FP8 KV, up to 8 sequences of "
            "262,144 tokens subject to available memory. NVIDIA's 1M shared cache figure "
            "requires PLE offload. MTP speedup is excluded."
        ),
    ),
    _QWEN_SOURCE,
    (_SPARK,),
    "vLLM",
    262_144,
    streams=8,
    repacked_bytes=_QWEN_SCALE_EXPANSION,
)

_GPT_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
_GPT_METAL_REVISION = "277020131d524f06bed5f66b694a92ed7f6e5224"
# gpt_oss/metal/source/model.c wraps the mapping in place. context.c:139
# allocates float K and V for every block, even those reading just 128 rows.
GPT_METAL = LocalRecipe(
    QuantizationProfile(
        precision_key="mxfp4",
        label="MXFP4 · OpenAI Metal",
        source_repo="openai/gpt-oss-120b",
        source_revision=_GPT_REVISION,
        artifact_variant="metal/model.bin",
        source_url=f"https://huggingface.co/openai/gpt-oss-120b/blob/{_GPT_REVISION}/metal/model.bin",
        source_downloads=0,
        captured_at=_REVIEWED,
        source_kind="exact",
        container="metal",
        quant_algo="OpenAI Metal MXFP4 experts",
        kv_cache_format="FP32",
        kv_cache_bytes_per_elem=4,
        group_size=32,
        storage_format_counts={},
        total_weight_bytes_override=65_238_253_568,
        compute_precision_shares={"bf16": 1.0},
        # Same active operator mix as the native MXFP4 checkpoint.
        active_weight_bytes_per_param_override=0.9680790588235295,
        quantized=("MXFP4 routed experts",),
        retained=("BF16 shared weights",),
        storage_evidence="Pinned metal/model.bin file size including metadata",
        active_traffic_evidence="Native routed MXFP4 and retained BF16 traffic proxy",
        compute_evidence="estimated BF16 equivalent, Metal FP32 activation kernels uncalibrated",
        runtime_evidence="OpenAI reference Metal implementation on Apple Silicon",
        notes=(
            "OpenAI reference Metal build on Apple Silicon. Budget the entire mapped file "
            "and all 36 layers of FP32 KV for one configured context. Set --context-length "
            "to the request budget. This is a capacity estimate. Peak memory, Metal kernel "
            "speed and production readiness are unverified."
        ),
    ),
    f"https://github.com/openai/gpt-oss/blob/{_GPT_METAL_REVISION}/README.md#reference-metal-implementation",
    _MACS,
    "OpenAI Metal",
    131_072,
    full_window_cache=True,
)

_LAGUNA_REVISION = "19036076775e9ba6758595f78af99cb976ef8ff0"
LAGUNA_GGUF = LocalRecipe(
    QuantizationProfile(
        precision_key="mxfp4",  # Four-bit compatibility slot only.
        label="Q4_K_M · Ollama GGUF",
        source_repo="poolside/Laguna-S-2.1-GGUF",
        source_revision=_LAGUNA_REVISION,
        source_url=f"https://huggingface.co/poolside/Laguna-S-2.1-GGUF/blob/{_LAGUNA_REVISION}/laguna-s-2.1-Q4_K_M.gguf",
        source_downloads=0,
        captured_at=_REVIEWED,
        source_kind="exact",
        container="gguf",
        quant_algo="GGUF mixed Q4_K_M",
        scheme=QuantizationScheme("Q4_K_M", (256,), "GGUF K-quant scales and minima"),
        kv_cache_format="F16",
        kv_cache_bytes_per_elem=2,
        group_size=256,
        storage_format_counts={},
        total_weight_bytes_override=96_031_829_760,
        compute_precision_shares={"bf16": 1.0},
        active_weight_bytes_per_param_override=17 / 16,
        quantized=("mixed K-quant routed weights",),
        retained=("higher precision signal path",),
        storage_evidence="Pinned Q4_K_M GGUF size, also the Ollama q4_K_M model layer size",
        active_traffic_evidence="Conservative Q8_0 traffic proxy for mixed active matrices",
        compute_evidence="estimated BF16 equivalent for weight-only GGUF, no FP4 peak",
        runtime_evidence="Poolside reports Ollama on Mac Studio and DGX Spark",
        notes=(
            "Ollama Q4_K_M on a 128 GB or larger Mac Studio (Metal) or DGX Spark. "
            "Poolside did not specify the Mac chip. The pinned file is 96.03 GB despite "
            "smaller card estimates. Assume one sequence with F16 KV and conservatively "
            "reserve full windows. The GGUF ships with a 262,144-token limit. "
            "No DFlash, YaRN extension or measured speed is assumed."
        ),
    ),
    "https://huggingface.co/poolside/Laguna-S-2.1-NVFP4/blob/826aacdf6d8b2699d4e367def6f17c83b06044c2/README.md",
    (*_MACS, _SPARK),
    "Ollama",
    262_144,
    full_window_cache=True,
)

_LAGUNA_REPO = "poolside/Laguna-S-2.1-NVFP4"
_LAGUNA_NV_REV = "826aacdf6d8b2699d4e367def6f17c83b06044c2"
_LAGUNA_CARD = f"https://huggingface.co/{_LAGUNA_REPO}/blob/{_LAGUNA_NV_REV}/README.md"
LAGUNA_DRAFT = "https://huggingface.co/poolside/Laguna-S-2.1-DFlash-NVFP4/tree/b3b5921a900b9e0a1e27e50bdaeb480692a6d19b"
LAGUNA_NVFP4 = LocalRecipe(
    QuantizationProfile(
        precision_key="nvfp4",
        label="NVFP4 · vLLM",
        source_repo=_LAGUNA_REPO,
        source_revision=_LAGUNA_NV_REV,
        source_downloads=33_592,
        captured_at=_REVIEWED,
        source_kind="exact",
        quant_algo="compressed-tensors NVFP4",
        kv_cache_format="BF16",
        kv_cache_bytes_per_elem=2,
        group_size=16,
        storage_format_counts={},
        total_weight_bytes_override=99_697_287_856,
        compute_precision_shares={"bf16": 1.0},
        active_weight_bytes_per_param_override=2.0,
        quantized=("Routed projections in layers 1–39",),
        retained=("Shared experts, dense layer, attention and experts in layers 40–47",),
        storage_evidence="Pinned index total_size, conservatively above the card's approximate size",
        active_traffic_evidence="BF16 upper bound for mixed-precision reads",
        compute_evidence="estimated BF16 throughput for mixed experts",
        runtime_evidence="Poolside's single-device vLLM 0.25.1 recipe",
        notes=(
            "Requires native NVIDIA NVFP4 and vLLM. Model the 0.25.1 Spark recipe with "
            "262,144 tokens per request and at most 32 sequences. Other Blackwell devices "
            "are extrapolations. Allow extra startup memory and limit compilation to MAX_JOBS=4. "
            "Use the matched DFlash-NVFP4 companion for speculation. The indexed checkpoint "
            "is 99.70 GB. Loading peak and speed require calibration."
        ),
    ),
    _LAGUNA_CARD,
    (),
    "vLLM",
    262_144,
    streams=32,
    version="0.25.1",
    vendors=("nv",),
    native_nvfp4=True,
)

_LFM_BASE = "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF"
_LFM_REV = "e7caca5d835a3901a8e0d63e94009429bafafdfc"
LFM_Q4 = LocalRecipe(
    QuantizationProfile(
        precision_key="mxfp4",
        label="Q4_K_M · llama.cpp",
        source_repo="LiquidAI/LFM2.5-2.6B-GGUF",
        source_revision=_LFM_REV,
        source_url=f"{_LFM_BASE}/blob/{_LFM_REV}/LFM2.5-2.6B-Q4_K_M.gguf",
        source_downloads=0,
        captured_at=_REVIEWED,
        source_kind="exact",
        container="gguf",
        quant_algo="GGUF mixed Q4_K_M",
        scheme=QuantizationScheme("Q4_K_M", (256,), "GGUF K-quant scales and minima"),
        kv_cache_format="F16",
        kv_cache_bytes_per_elem=2,
        group_size=256,
        storage_format_counts={},
        total_weight_bytes_override=1_674_455_040,
        compute_precision_shares={"bf16": 1.0},
        quantized=("Mixed K-quant language weights",),
        retained=("Higher precision tensors included in file size",),
        storage_evidence="Pinned GGUF file bytes including headers",
        notes=(
            "LiquidAI llama.cpp build. Assume full GPU residency on one CUDA or Metal device, "
            "one sequence, F16 cache and no drafter. Loader overhead and throughput are unmeasured."
        ),
    ),
    f"{_LFM_BASE}/blob/{_LFM_REV}/README.md",
    (),
    "llama.cpp",
    131_072,
    vendors=("nv", "apple"),
)

LOCAL_RECIPES = {
    ("qwen38-flash-next", QWEN_RTX.profile.artifact_id): QWEN_RTX,
    ("qwen38-flash-next", QWEN_SPARK.profile.artifact_id): QWEN_SPARK,
    ("gpt-oss-120b", GPT_METAL.profile.artifact_id): GPT_METAL,
    ("laguna-s-2-1", LAGUNA_GGUF.profile.artifact_id): LAGUNA_GGUF,
    ("laguna-s-2-1", LAGUNA_NVFP4.profile.artifact_id): LAGUNA_NVFP4,
    ("lfm2.5-2.6b", LFM_Q4.profile.artifact_id): LFM_Q4,
}


@dataclass(frozen=True)
class ConditionalSetup:
    label: str
    description: str
    source: str
    context: int
    checkpoint_bytes: int
    artifact_url: str
    captured_at: str = _REVIEWED
    kind: str = "SSD"


_ANGEL = "https://huggingface.co/AngelSlim/Hy4-flash-GGUF"
_ANGEL_REVISION = "c50d4dd30be42f2b91138e5731de0e2f32ad56b2"
_DEEPSEEK_MAC = ConditionalSetup(
    "DwarfStar Q2 · SSD streaming",
    "DeepSeek V4 Pro 0813 pro-q2-imatrix on a 128 GB Mac Studio. Allow 464.63 GB "
    "on local SSD for the GGUF. Use Metal with --ssd-streaming --ctx 32768 --nothink. "
    "Use the automatic bounded expert cache and check the startup budget for non-routed "
    "weights, KV, scratch and OS memory. Slow generation for inspection only. "
    "SSD performance and peak memory are unmodeled.",
    "https://github.com/antirez/ds4/blob/f9d70f7b2b962523c4d93624d1ff1651153031df/docs/SSD_STREAMING.md",
    32_768,
    464_627_334_560,
    "https://huggingface.co/antirez/deepseek-v4-gguf/blob/f71f23d552d664e523b422157b2befbf74040380/"
    "DeepSeek-V4-Pro-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-Instruct-imatrix-0813.gguf",
)
_HY4_MAC = ConditionalSetup(
    "AngelSlim Q4_K_M · SSD-mapped Engram",
    "Patched llama.cpp Metal on a 128 GB Mac, tested on M5 Max. Keep both GGUF shards "
    "(168.35 GB) on local SSD for lazy mapping of ~59 GiB of Engram. The author reports "
    "105.5 GiB with four slots sharing 262,144 F16 KV positions and ubatch 512, "
    "with a 112 GiB wired limit. A 512K pool at ubatch 1024 failed. "
    "Page residency and SSD performance are unmodeled.",
    f"{_ANGEL}/blob/{_ANGEL_REVISION}/README_MAC-Metal.md",
    262_144,
    104_986_517_504 + 63_360_616_128,
    f"{_ANGEL}/tree/{_ANGEL_REVISION}",
)
_HY4_SPARK = ConditionalSetup(
    "AngelSlim SPARK-4Bit · SSD-mapped PLE",
    "Patched llama.cpp CUDA on DGX Spark. Keep the 162.51 GB GGUF on local SSD "
    "with CPU PLE, --load-mode mmap --lazy-mode on --no-host. CPU and GPU share RAM. "
    "One slot with F16 KV and up to 196,608 tokens. Reduce context under memory pressure. "
    "Page residency and SSD performance are unmodeled.",
    f"{_ANGEL}/blob/{_ANGEL_REVISION}/README_SPARK-4Bit.md",
    196_608,
    162_509_777_248,
    f"{_ANGEL}/blob/{_ANGEL_REVISION}/Hy4-flash-SPARK-4Bit.gguf",
)
_QWEN_DISK = ConditionalSetup(
    "FP4-Local · Spark · disk PLE",
    "On DGX Spark, NVIDIA reports a shared 1M FP8 KV pool with VLLM_PLE_TABLE_MEMORY=disk "
    "and eugr/spark-vllm-b12x. Up to eight sequences, 262,144 tokens each. "
    "Allow 102.2 GB for the safetensors files. Page residency and SSD performance are unmodeled.",
    _QWEN_SOURCE,
    262_144,
    102_192_011_716,  # 21 files including safetensors headers.
    f"https://huggingface.co/{_QWEN_REPO}/tree/{_QWEN_REVISION}/tensors",
)


_ERGO_TREE = "https://huggingface.co/antirez/ergo-gguf"
_ERGO_REV = "6d4d3445d2d0a91250a5c898e1a4fbe05584ef16"
_ERGO_SSD = ConditionalSetup(
    "DwarfStar IQ2_XXS / Q2_K · SSD streaming",
    "The publisher tested a 368.11 GB GGUF on DGX Spark, Apple M5 Max and AMD Strix Halo. "
    "Use fast local SSD storage and an Ergo-capable DwarfStar build. The example uses "
    "--ssd-streaming --ctx 8192 with reasoning enabled. Peak residency and SSD speed are unmodeled.",
    f"{_ERGO_TREE}/blob/{_ERGO_REV}/README.md",
    8192,
    368_112_467_968,
    f"{_ERGO_TREE}/blob/{_ERGO_REV}/Ergo-IQ2_XXS-Q2_K.gguf",
)

_GLM_LOCAL = "https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local"
_GLM_REV = "76348ddb2be2e35e39ecfc00e75dc07703f4f3d5"
_GLM_RTX = ConditionalSetup(
    "FP4-Local · 2 × RTX PRO 6000 Blackwell",
    "NVIDIA's vLLM release-10142026 container uses compressed scales, TP2, decode context "
    "parallelism 2, up to 8 sequences and 7.65 GB of FP8 cache per device. The launcher "
    "requests 98.5% GPU memory, above this planner's 98% limit. Verify allocation on the host.",
    f"{_GLM_LOCAL}/blob/{_GLM_REV}/README.md",
    1_048_576,
    177_421_592_008,
    f"{_GLM_LOCAL}/tree/{_GLM_REV}",
    kind="RTX",
)
_GLM_TENSORFOLD = ConditionalSetup(
    "TensorFold EXL3 4 bpw · 2 × RTX PRO 6000 Blackwell",
    "Requires two discrete 96 GB cards and the supplied CUDA 13 build. The 175.64 GB checkpoint "
    "is repacked at launch. DENSE=q8, HEAD=q8, DFlash2, KV sharding, vision and desktop use "
    "change free VRAM. Check the rank logs for the allocated window and prompt cache. "
    "The 1,048,576-token maximum depends on those settings.",
    "https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold/tree/61ef814d790a22f942bd030e36f8c38e72fa90b0",
    1_048_576,
    175_642_267_944,
    "https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold/tree/76c0b5173166d2795dd48860f45d8224817f894c",
    kind="RTX",
)
_GLM_SPARK = replace(
    _GLM_RTX,
    label="FP4-Local · 2 × DGX Spark",
    description=(
        "NVIDIA's two-node example uses eugr/spark-vllm-b12x with the compressed-scale loader, "
        "FP8 KV, 87% utilization, four sequences and 500,000 tokens per request. "
        "The separate EXL3 option uses TensorFold. The vLLM loader peak and MTP cache are unmodeled."
    ),
    context=500_000,
    kind="FP4-Local",
)


def conditional_setup(model_key: str, gpu: GPU) -> ConditionalSetup | None:
    """Reference-only recipes. Never promote these to a resident fit or speed."""
    if model_key == "amazon-ergo" and gpu.key in {
        _SPARK,
        "MAC_STUDIO_M5_MAX",
        "RYZEN_AI_MAX_395_128",
    }:
        return _ERGO_SSD
    if gpu.mem < 128e9 or gpu.node_size != 1:
        return None
    if gpu.key == _SPARK:
        return {"hy4-flash": _HY4_SPARK, "qwen38-flash-next": _QWEN_DISK}.get(model_key)
    if gpu.key in _MAC_128:
        return {"hy4-flash": _HY4_MAC, "deepseek-v4-pro": _DEEPSEEK_MAC}.get(model_key)
    return None


def setup_references(model_key: str, gpu: GPU, count: int) -> tuple[ConditionalSetup, ...]:
    if model_key == "glm53f" and count >= 2:
        if gpu.key in _RTX and gpu.mem >= 96e9:
            return _GLM_RTX, _GLM_TENSORFOLD
        if gpu.key == _SPARK and gpu.node_size == 1:
            return (_GLM_SPARK,)
    setup = conditional_setup(model_key, gpu)
    return (setup,) if setup else ()
