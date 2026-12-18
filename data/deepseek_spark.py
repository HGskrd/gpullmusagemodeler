"""Mia AI Lab's paired GB10 recipes, reviewed 2026-12-18.

The two EXL3 indices omit Engram. Each deployment also needs shards 47–48
of its own base release on disk. Neither recipe loads those tables in full.
"""

from dataclasses import dataclass

from .specs import QuantizationProfile, QuantizationScheme

_REPO = "https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/"


@dataclass(frozen=True)
class TensorFoldRecipe:
    profile: QuantizationProfile
    source: str
    pool_tokens: int
    bytes_per_token: int
    cache_precision: str
    streams: int = 4

    @property
    def pool_bytes(self) -> int:
        return self.pool_tokens * self.bytes_per_token

    @property
    def description(self) -> str:
        return (
            "TensorFold requires two DGX Sparks per replica, one rank per Spark, "
            "with a direct dual-rail ConnectX-7 link. "
            f"About {self.profile.total_weight_bytes / 2e9:.1f} GB of weights per Spark. "
            "Engram requires the matching 202.758 GB FP8 tables on NVMe (base shards 47–48). "
            f"Up to {self.streams} streams share {self.pool_tokens:,} KV positions per replica, "
            f"replicated on each Spark ({self.profile.kv_cache_format}). "
            "Allow for OS and page cache pressure. NVMe latency, vision, expert pruning and "
            "DSpark speedup are excluded. Throughput and quantized quality need calibration."
        )


def _exl3(
    repo: str, revision: str, size: int, bpw: str, layers: str, cache: str
) -> QuantizationProfile:
    # Compatibility slot only. The artifact has its own encoding and execution path.
    # Bound routed reads at 3 bits and retain the native conservative BF16
    # estimate for the rest. The mixed bitrate is not a traffic or FLOP rate.
    routed = 40 * 6 * 3 * 5120 * 2304 / 16e9
    return QuantizationProfile(
        precision_key="mxfp4",
        label=f"EXL3 {bpw} bpw",
        source_repo=f"Mia-AiLab/{repo}",
        source_revision=revision,
        source_downloads=0,
        captured_at="2026-12-18",
        source_kind="exact",
        quant_algo="EXL3 mul1",
        scheme=QuantizationScheme("EXL3", (), "per-matrix EXL3 scales"),
        kv_cache_format=cache,
        kv_cache_bytes_per_elem=1,
        group_size=None,
        storage_format_counts={},
        total_weight_bytes_override=size,
        host_weight_bytes_override=0,
        compute_precision_shares={"bf16": 1.0},
        active_weight_bytes_per_param_override=routed * 3 / 8 + (1 - routed) * 2,
        quantized=(layers, "mixed dense projections, 6-bit head and 4-bit DSpark"),
        retained=("native vision tower", "external FP8 Engram on NVMe"),
        storage_evidence="indexed EXL3 tensor bytes excluding external Engram",
        active_traffic_evidence="3 bits per routed weight plus BF16 for other active operators",
        compute_evidence="estimated BF16 equivalent, no native FP4 peak",
        runtime_evidence="Mia AI Lab TensorFold TP2 on paired DGX Sparks",
        notes="EXL3 including vision and DSpark. Requires separate FP8 Engram shards on NVMe.",
    )


FLASH_1017 = TensorFoldRecipe(
    _exl3(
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
    2048,
    "fp4",
)
FLASH_1214 = TensorFoldRecipe(
    _exl3(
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
    1790,
    "fp8",
)
TENSORFOLD_RECIPES = {
    ("deepseek-v4.1-flash", FLASH_1017.profile.artifact_id): FLASH_1017,
    ("deepseek-v4.1-flash-1214", FLASH_1214.profile.artifact_id): FLASH_1214,
}
