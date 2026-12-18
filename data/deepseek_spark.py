"""Mia AI Lab GB10 deployments, reviewed 2026-12-18.

Checkpoint identity and package bytes come from the pinned HF revisions.
Runtime budgets, limits and topology come from the separately pinned launchers.
Memory values are per Spark unless explicitly described as per replica.
"""

from dataclasses import dataclass, replace

from .checkpoints import MODEL_QUANTIZATION_PROFILES
from .specs import QuantizationProfile, QuantizationScheme

_GIB = 1 << 30
_MIB = 1 << 20
_GITHUB = "https://github.com/MiaAI-Lab/"
_REPO = _GITHUB + "DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/"
_PAIR = (
    "Requires a direct dual-rail ConnectX-7 link. "
    "Engram requires the matching 202.758 GB FP8 tables on NVMe (base shards 47–48). "
    "Allow for OS and page cache pressure. NVMe latency and expert pruning are excluded."
)


@dataclass(frozen=True)
class SparkRecipe:
    profile: QuantizationProfile
    source: str
    pool_tokens: int  # Logical positions across the replica, never multiplied by TP.
    pool_bytes: float  # Rank-local physical allocation, including any padding.
    cache_precision: str
    tp: int
    context: int
    requirements: str
    streams: int = 4
    runtime: str = "TensorFold"
    draft: str = "DSpark"
    rank_weights: float = 0  # Zero uses balanced checkpoint bytes as a proxy.
    fixed_bytes: float = 0  # Slot state, prompt or draft allocations outside the target pool.
    runtime_floor_bytes: float = 0
    free_floor_bytes: float = 0
    # Fixed launcher utilization, when specified. The scenario cap must allow it.
    min_utilization: float = 0
    page_tokens: int = 1
    max_output: int = 0
    routed_experts: int = 0
    reserve_reply: bool = True
    nvme_engram: bool = False
    headless: bool = False
    direct_pair: bool = False
    min_link_gbps: int = 0
    # Model card, INT8 kernel, 123 held-out 4K conversations vs source weights.
    top1_agreement_pct: float | None = None

    @property
    def format_label(self) -> str:
        return "EXL3" if self.profile.format_scheme.encoding == "EXL3" else "MXFP4/FP8"

    @property
    def weights_per_rank(self) -> float:
        return self.rank_weights or self.profile.total_weight_bytes / self.tp

    @property
    def bytes_per_token(self) -> float:
        return self.pool_bytes / self.pool_tokens

    @property
    def description(self) -> str:
        return (
            f"{self.runtime} TP{self.tp} requires {self.tp} DGX Spark{'s' if self.tp > 1 else ''} "
            f"per replica, one rank per Spark. About {self.weights_per_rank / 1e9:.2f} GB of weights "
            f"and {self.pool_bytes / 1e9:.2f} GB of target KV per Spark ({self.profile.kv_cache_format}). "
            f"Concurrency limit {self.streams}, {self.context:,} tokens per request "
            f"and {self.pool_tokens:,} KV positions per replica. {self.requirements} "
            f"Estimates exclude vision and {self.draft} speedup. Throughput and quantized quality "
            "need calibration."
        )


def _package(
    repo: str,
    revision: str,
    size: int,
    bpw: str,
    cache: str,
    quantized: str,
    retained: str,
    *,
    runtime: str = "TensorFold",
    cache_bpe: float = 1,
) -> QuantizationProfile:
    # The HF trees include safetensors headers. Do not use the routed-expert
    # bitrate for dense operators, resident weights or native FP4 throughput.
    return QuantizationProfile(
        precision_key="mxfp4",
        label=f"EXL3 {bpw} bpw",
        source_repo=repo,
        source_revision=revision,
        source_downloads=0,
        captured_at="2026-12-18",
        source_kind="exact",
        quant_algo="EXL3",
        scheme=QuantizationScheme("EXL3", (), "per-matrix EXL3 scales"),
        kv_cache_format=cache,
        kv_cache_bytes_per_elem=cache_bpe,
        group_size=None,
        storage_format_counts={},
        total_weight_bytes_override=size,
        host_weight_bytes_override=0,
        compute_precision_shares={"bf16": 1.0},
        active_weight_bytes_per_param_override=2.0,
        quantized=(quantized,),
        retained=(retained,),
        storage_evidence="Pinned HF tree, sum of safetensors file bytes including headers",
        active_traffic_evidence="Conservative BF16 active traffic proxy, independent of EXL3 storage",
        compute_evidence="estimated BF16 equivalent, no native FP4 peak or draft acceleration",
        runtime_evidence=f"Mia AI Lab patched {runtime} on DGX Spark",
        notes=f"DGX Spark only. Patched {runtime} required. {quantized}. {retained}.",
    )


def _paired_exl3(
    repo: str, revision: str, size: int, bpw: str, layers: str, cache: str
) -> QuantizationProfile:
    # Compatibility slot only. The artifact has its own encoding and execution path.
    # Bound routed reads at 3 bits and retain the native conservative BF16
    # estimate for the rest. The mixed bitrate is not a traffic or FLOP rate.
    routed = 40 * 6 * 3 * 5120 * 2304 / 16e9
    profile = _package(
        f"Mia-AiLab/{repo}",
        revision,
        size,
        bpw,
        cache,
        layers,
        "native vision tower",
    )
    return replace(
        profile,
        quant_algo="EXL3 mul1",
        active_weight_bytes_per_param_override=routed * 3 / 8 + (1 - routed) * 2,
        quantized=(layers, "mixed dense projections, 6-bit head and 4-bit DSpark"),
        retained=("native vision tower", "external FP8 Engram on NVMe"),
        storage_evidence="indexed EXL3 tensor bytes excluding external Engram",
        active_traffic_evidence="3 bits per routed weight plus BF16 for other active operators",
        compute_evidence="estimated BF16 equivalent, no native FP4 peak",
        runtime_evidence="Mia AI Lab TensorFold TP2 on paired DGX Sparks",
        notes="EXL3 including vision and DSpark. Requires separate FP8 Engram shards on NVMe.",
    )


FLASH_1017 = SparkRecipe(
    _paired_exl3(
        "DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw",
        "45ee5d0fd106c94a3d77f721e09cbb2f50e5a16b",
        210_580_703_416,
        "2.90",
        "3-bit routed experts, 2-bit in layers 18–22",
        "compressed FP4, estimated 2 KiB/token",
    ),
    _REPO + "c7f2b85100f0a7b099c92a4e21825e30d93c9c51",
    # v1017 docs/memory-and-safety.md reports ~1.8 GiB for the full
    # window. Round up to 2 GiB and keep the default unsharded pool.
    1_048_576,
    1_048_576 * 2048,
    "fp4",
    2,
    1_048_576,
    "Shared pool replicated on each Spark. " + _PAIR,
    nvme_engram=True,
    direct_pair=True,
    min_link_gbps=200,
    reserve_reply=False,  # Preserve the original steady-state occupancy model.
)
FLASH_1214 = SparkRecipe(
    _paired_exl3(
        "DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw",
        "deadcf390b3057d7d4b359ba26dc42fb9a071635",
        212_843_367_044,
        "2.92",
        "3-bit routed experts, 2.5-bit in layers 18–25",
        "FP8 MLA, 1,790 B/token",
    ),
    _REPO + "e3571c7a4017cc47455e8a69ea9649f9c5df6448",
    # scripts/config.sh defaults and README Main Settings (KV_SPLIT=0).
    1_572_864,
    1_572_864 * 1790,
    "fp8",
    2,
    1_048_576,
    "Shared pool replicated on each Spark. " + _PAIR,
    nvme_engram=True,
    direct_pair=True,
    min_link_gbps=200,
    top1_agreement_pct=97.13,
    reserve_reply=False,  # Preserve the original steady-state occupancy model.
)


FLASH_1214_SINGLE = SparkRecipe(
    _package(
        "Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark",
        "79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0",
        116_493_295_016,
        "1.55",
        "5-bit MLA",
        "Stock mul1 with adaptive 1.50 bpw DSpark",
        "Native vision, external FP8 Engram",
    ),
    _GITHUB
    + "DeepSeek-V4.1-Flash-1214-One-DGX-Spark/tree/b08c3201e943558f85cfce5b90d933b53051b542",
    # scripts/config.sh's TP=1 branch overrides the TP=2 table in the README.
    1_048_576,
    1790 * _MIB,
    "q5",
    1,
    1_048_576,
    "107.6 GiB loaded. Requires a dedicated headless host, spark-attic display reclamation "
    "(2,044 MiB), kernel memory tuning and about 117–118 GiB free before launch. "
    "Shared KV pool. Pack matching Engram shards 47–48 on NVMe (about 600 GiB disk recommended). "
    "No credit for reclaimed memory or NVMe speed.",
    rank_weights=107.6 * _GIB,
    headless=True,
    top1_agreement_pct=93.43,
    nvme_engram=True,
    max_output=131_072,
)

# SparkInfer stock432. The reported pool varies by boot. Estimate the bytes
# for one observed allocation using the 21 C4 and 20 C128 layers, the 128-row
# local window on all 43 layers and the base FP8 index-key proxy.
_FLASH_POOL = 439_622
FLASH_0731 = SparkRecipe(
    _package(
        "0xSero/deepseek-v4-flash-0731-spark",
        "ce5ff0f1efb2e184aafc759d281bfae47d3a359c",
        106_816_685_560,
        "3.0",
        "NVFP4 MLA stock432",
        "REAP K216, EXL3 Trellis routed experts",
        "FP8/BF16 non-routed tensors",
        runtime="SparkInfer",
        cache_bpe=432 / 512,
    ),
    _GITHUB + "DeepSeek-v4-Flash-One-DGX-Spark/tree/fdcd538fbf95fb15b2d6850db9613d22b2c889b8",
    _FLASH_POOL,
    432 * (43 * 128 + 21 * (_FLASH_POOL // 4) + 20 * (_FLASH_POOL // 128))
    + 132 * 21 * (_FLASH_POOL // 4),
    "nvfp4",
    1,
    384_000,
    "REAP retains 216 of 256 experts. Requires the patched 432-byte launcher, 94% utilization, "
    "at least 114.3 GiB free at launch and the 8,224-token workspace setting. "
    "Loaded weights are estimated from checkpoint size. The observed pool varies by boot. "
    "Budget an extra 3 GB for the K64 draft.",
    streams=1,
    runtime="SparkInfer",
    fixed_bytes=3e9,
    min_utilization=0.94,
    routed_experts=216,
)

_GLM_FLASH = _package(
    "Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw",
    "f286c77acef9b5bfe7db601b137a4c496afd6bd8",
    103_886_386_676,
    "2.5",
    "paged FP8",
    "2.5-bit routed experts, 5/6-bit dense, attention and head",
    "Native recurrent state layout",
)
_GLM_FLASH_SOURCE = (
    _GITHUB + "GLM-5.3-Flash-1210-DGX-Spark/tree/ccfc2be6681f76d3dcd9bc1e83865cccc8ec5a00"
)
_GLM_DRAFT = " DFlash2 is non-commercial. Check the actual free memory before startup."
GLM_FLASH_SINGLE = SparkRecipe(
    replace(_GLM_FLASH, label="EXL3 2.5 bpw · TP1"),
    _GLM_FLASH_SOURCE,
    1574 * 512,
    5.22 * _GIB,
    "fp8",
    1,
    786_432,
    "100.29 GiB loaded, shared pool, 638 MiB fixed per stream, 1 GiB prompt cache "
    "and 4.5 GiB OS reserve." + _GLM_DRAFT,
    rank_weights=100.29 * _GIB,
    fixed_bytes=4 * 638 * _MIB + _GIB,
    free_floor_bytes=4.5 * _GIB,
    page_tokens=512,
    draft="DFlash2",
)
GLM_FLASH_PAIR = SparkRecipe(
    replace(_GLM_FLASH, label="EXL3 2.5 bpw · TP2", artifact_variant="tp2"),
    _GLM_FLASH_SOURCE,
    8196 * 512,
    27.20 * _GIB,
    "fp8",
    2,
    1_048_576,
    "ConnectX-7 RoCE v2 and NFS. 54.86 GiB loaded per Spark, shared pool, 431 MiB fixed "
    "per stream, 5 GiB prompt cache and 6.5 GiB OS reserve." + _GLM_DRAFT,
    rank_weights=54.86 * _GIB,
    fixed_bytes=4 * 431 * _MIB + 5 * _GIB,
    free_floor_bytes=6.5 * _GIB,
    page_tokens=512,
    draft="DFlash2",
)

# Inkling patches 0009 and 0086: 64 code + 8 scale bytes for each K and V
# row, 4 KV heads per rank. Global layers share pages. Local rings are per slot.
_INKLING_ROW = 2 * (64 + 8) * 4
INKLING_2_SMALL = SparkRecipe(
    _package(
        "Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw",
        "d67aa2509538c010f19961d9caffa2a25d532ac5",
        205_205_749_976,
        "2.55",
        "paged INT4",
        "Stock mcg 2/3/4-bit routed experts",
        "BF16/FP32 dense, vision and MTP tensors",
        cache_bpe=72 / 128,
    ),
    _GITHUB + "Inkling-2-Small-DGX-Sparks/tree/5afbcadbda186aba19dd33fb565f8b96330102de",
    1_048_576,
    1_048_576 * 8 * _INKLING_ROW,
    "int4",
    2,
    524_288,
    "Stock checkpoint, ConnectX-7 RoCE v2 and NCCL. Assumes an even split of checkpoint "
    "bytes between ranks. Eight global layers share 1,024-token pages. Budget 40 local 1,024-token "
    "rings per stream, a 1.03 GiB FP8 draft pool and tiled prefill in runtime scratch.",
    fixed_bytes=4 * 40 * 1024 * _INKLING_ROW + 1.03 * _GIB,
    page_tokens=1024,
)

# GLM memplan.py allocates ceil((context + max_rows)/CP) + 1 local rows.
# The documented hcp rank-0 estimate (93.75 GiB) already includes target KV
# and buffers. Add the larger 3,072-row prompt chunks, kept prompts and draft.
_GLM_POOL_BYTES = (((499_712 + 16 + 2) // 3) + 1) * 39_072
GLM_53 = SparkRecipe(
    _package(
        "Mia-AiLab/GLM-5.3-EXL3-2.75bpw-TensorFold",
        "2d747d0e30eca6e3fe37ba63c471cdf9172faa83",
        292_737_786_480,
        "2.75",
        "FP4 latent, BF16 rotary and index keys",
        "2–4 bit routed experts, Q4 dense at load",
        "BF16 non-expert checkpoint tensors",
    ),
    _GITHUB + "GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/tree/eb6414b488c3bc58605cad3dc96391c7584d6bec",
    499_712,
    _GLM_POOL_BYTES,
    "fp4",
    3,
    499_712,
    "Requires a ConnectX-7 RoCE triangle and patched three-rank partition. "
    "About 86 GiB loaded per Spark. Context parallelism stores every third token. "
    "Allow 10 GiB startup overhead and check MemAvailable on every Spark before launch. "
    "Keep at least 4 GiB free on each. CP communication needs calibration.",
    streams=1,
    rank_weights=86 * _GIB,
    fixed_bytes=(93.75 - 86 + 1.05 + 1 + 0.3) * _GIB - _GLM_POOL_BYTES,
    runtime_floor_bytes=10 * _GIB,
    free_floor_bytes=4 * _GIB,
)

ERGO = SparkRecipe(
    _package(
        "Mia-AiLab/Ergo-1.1T-EXL3-v2-2.5bpw",
        "c4241de67ae8defaa3a88cac726ac816c8450620",
        361_713_700_500,
        "2.5",
        "5-bit Hadamard KV, fixed slots",
        "mul1 routed experts and runtime Q8 dense projections",
        "Higher-precision dense checkpoint tensors",
        cache_bpe=5 / 8,
    ),
    _GITHUB + "Ergo-1.1T-DGX-Sparks/tree/db871cc7ffa80b333e8d105a9df3a85ccb217b90",
    4 * 524_288,
    11.29 * _GIB,
    "q5",
    4,
    524_288,
    "Requires dual-HCA ConnectX-7 RoCE v2 or the switchless launcher. Each Spark holds "
    "86.36 GiB weights (86.75 GiB reserved), 11.29 GiB target KV in four fixed slots "
    "and 1.96 GiB Ergo-dspark including draft KV. Slots cannot borrow capacity.",
    rank_weights=86.36 * _GIB,
    fixed_bytes=(86.75 - 86.36 + 1.96) * _GIB,
)

# Reviewed 2026-12-18. README, scripts/config.sh, scripts/common.sh and
# ds41f-4xgx10-switchless/docs/engine.md (memory table). The four compressed
# layers retain 3 half-rate + 1 full-rate rows at 356 B each, replicated.
# Fixed windows: 40 layers × 256 entries × 528 B per live slot. Rank files
# include DSpark. The runtime allowance is a planning floor, not a measured
# high-water mark: ~6 GiB prefill, 4 GiB Engram cache, ~6 GiB for graph,
# staging, routing, RoPE, vision and other buffers. Exclude optional adaptive
# session caching, spill and attic reclamation from live capacity.
FLASH_1214_QUAD = SparkRecipe(
    replace(
        MODEL_QUANTIZATION_PROFILES["deepseek-v4.1-flash", "mxfp4"],
        label="Native MXFP4/FP8 · Spark TP4",
        source_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        source_revision="8108c1f477ea07125394e8be834696f6f9b13cfe",
        artifact_variant="dsgb10-tp4",
        captured_at="2026-12-18",
        total_weight_bytes_override=510_286_023_000,
        host_weight_bytes_override=0,
        kv_cache_format="FP4 compressed + FP8 window",
        compute_precision_shares={"bf16": 1.0},
        storage_evidence="Pinned 96,085-tensor index, including external Engram",
        runtime_evidence="Mia AI Lab DSGB10 TP4, 16 live slots",
        compute_evidence="Compute estimated with a conservative BF16 proxy, no speculative speedup",
        notes="Native mixed weights, repacked per Spark. NVMe Engram. Requires DSGB10.",
    ),
    _GITHUB
    + "DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/b338f887fa36a5d562d135f04c4b956a63e9d636",
    16 * 1_048_576,
    16 * (1_048_576 * 890 + 40 * 256 * 528),
    "fp4",
    4,
    1_048_576,
    "200 Gb/s RoCE switch or four-node ring. Native weights, 72.38 GiB rank files. "
    "Engram stays on NVMe (~50.7 GB per Spark). Allow ~650 GB free disk on rank 0 "
    "and ~200 GB on each worker. Estimated live KV and 16 GiB runtime floor per Spark. "
    "Excludes optional session store, NVMe latency and display memory reclamation.",
    streams=16,
    runtime="DSGB10",
    min_link_gbps=200,
    rank_weights=72.38 * _GIB,
    runtime_floor_bytes=16 * _GIB,
    free_floor_bytes=4 * _GIB,
    nvme_engram=True,
    max_output=262_144,
)

SPARK_RECIPES = {
    (key, recipe.profile.artifact_id): recipe
    for key, recipe in (
        ("deepseek-v4.1-flash", FLASH_1017),
        ("deepseek-v4.1-flash-1214", FLASH_1214),
        ("deepseek-v4.1-flash-1214", FLASH_1214_SINGLE),
        ("deepseek-v4.1-flash-1214", FLASH_1214_QUAD),
        ("deepseek-v4-flash", FLASH_0731),
        ("glm53f", GLM_FLASH_SINGLE),
        ("glm53f", GLM_FLASH_PAIR),
        ("inkling-2-small", INKLING_2_SMALL),
        ("glm53", GLM_53),
        ("amazon-ergo", ERGO),
    )
}
