"""Data checkpoints."""

from dataclasses import replace

from .model_archive import ARCHIVED_MODELS
from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES
from .specs import QuantizationProfile, QuantizationScheme, normalize_precision

QUANTIZATION_CAPTURED_AT = "2026-05-22"
DEEPSEEK_FLASH_DSPARK_BYTES = 10_862_838_300


def _nvfp4_profile(
    *,
    model_key: str,
    source_repo: str,
    source_revision: str,
    source_downloads: int,
    source_kind: str = "exact",
    storage_format_counts: dict[str, int] | None = None,
    compute_precision_shares: dict[str, float] | None = None,
    quantized: tuple[str, ...] = (),
    retained: tuple[str, ...] = (),
    total_weight_bytes_override: float | None = None,
    notes: str = "",
    captured_at: str = QUANTIZATION_CAPTURED_AT,
) -> tuple[tuple[str, str], QuantizationProfile]:
    return (
        (model_key, "nvfp4"),
        QuantizationProfile(
            precision_key="nvfp4",
            label="NVFP4",
            source_repo=source_repo,
            source_revision=source_revision,
            source_downloads=source_downloads,
            captured_at=captured_at,
            source_kind=source_kind,
            quant_algo="NVFP4",
            kv_cache_format="FP8",
            kv_cache_bytes_per_elem=1.0,
            group_size=16,
            storage_format_counts=storage_format_counts or {},
            compute_precision_shares=compute_precision_shares or {"nvfp4": 1.0},
            quantized=quantized,
            retained=retained,
            total_weight_bytes_override=total_weight_bytes_override,
            notes=notes,
        ),
    )


def _artifact_profile(
    *,
    model_key: str,
    precision_key: str,
    label: str,
    source_repo: str,
    source_revision: str,
    total_weight_bytes: float,
    compute_precision_shares: dict[str, float],
    quantized: tuple[str, ...],
    retained: tuple[str, ...],
    notes: str,
    quant_algo: str,
    kv_cache_format: str = "FP8",
    group_size: int | None = None,
    storage_format_counts: dict[str, int] | None = None,
    captured_at: str = "2026-09-02",
    container: str = "safetensors",
    scheme: QuantizationScheme | None = None,
    storage_evidence: str = "exact tensor bytes",
) -> tuple[tuple[str, str], QuantizationProfile]:
    inactive_expert_bytes = active_bpp = None
    if model_key in {"deepseek-v4-pro", "deepseek-v4-flash"}:
        # Pinned 0813/0731 configs. Every target block has three routed
        # projections per expert, including the three hash-routing layers.
        # MXFP4 and NVFP4 add a scale byte per 32 and 16 weights respectively.
        layers, experts, hidden, width = (
            (43, 256, 4096, 2048) if model_key == "deepseek-v4-flash" else (61, 384, 7168, 3072)
        )
        packed_bpp = 0.5 + 1 / (16 if precision_key == "nvfp4" else 32)
        inactive_expert_bytes = layers * (experts - 6) * 3 * hidden * width * packed_bpp
        if model_key == "deepseek-v4-flash":
            # The checkpoint includes the three DSpark layers. The target
            # reads one input row and keeps the full output projection.
            text = total_weight_bytes - DEEPSEEK_FLASH_DSPARK_BYTES - 2 * (129280 - 1) * hidden
            active_bpp = (text - inactive_expert_bytes) / 13e9
    return (
        (model_key, precision_key),
        QuantizationProfile(
            precision_key=precision_key,
            label=label,
            source_repo=source_repo,
            source_revision=source_revision,
            source_downloads=0,
            captured_at=captured_at,
            source_kind="exact",
            quant_algo=quant_algo,
            kv_cache_format=kv_cache_format,
            kv_cache_bytes_per_elem=2.0 if kv_cache_format == "BF16" else 1.0,
            group_size=group_size,
            storage_format_counts=storage_format_counts or {},
            compute_precision_shares=compute_precision_shares,
            quantized=quantized,
            retained=retained,
            total_weight_bytes_override=total_weight_bytes,
            inactive_expert_bytes=inactive_expert_bytes,
            active_weight_bytes_per_param_override=active_bpp,
            notes=notes,
            container=container,
            scheme=scheme,
            storage_evidence=storage_evidence,
        ),
    )


MODEL_QUANTIZATION_PROFILES: dict[tuple[str, str], QuantizationProfile] = dict(
    [
        _artifact_profile(
            model_key="qwen38-27b",
            precision_key="fp8",
            label="Official FP8",
            source_repo="Qwen/Qwen3.8-27B-FP8",
            source_revision="017b9c7af6b5689d5dd426a76e0bc077eb5ca20a",
            total_weight_bytes=30_863_648_224,
            storage_format_counts={"BF16": 3_082_220_272, "F8_E4M3": 24_699_207_680},
            compute_precision_shares={"fp8": 0.889, "bf16": 0.111},
            quantized=("language linear weights FP8",),
            retained=("vision, embeddings, norms, and excluded tensors BF16",),
            quant_algo="official block FP8",
            notes="Exact official FP8 shard inventory; 30.864 GB of indexed tensor data.",
        ),
        _artifact_profile(
            model_key="qwen38-27b",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/Qwen3.8-27B-NVFP4",
            source_revision="dbb8f445b3145f8a4c18ddc769f032d57d32867c",
            total_weight_bytes=21_921_428_072,
            compute_precision_shares={"nvfp4": 0.78, "fp8": 0.08, "bf16": 0.14},
            quantized=("language linear weights NVFP4", "supported projections FP8"),
            retained=("vision, embeddings, norms, and excluded tensors BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact indexed artifact footprint; compute-format shares are conservative tensor-role proxies pending full header classification.",
            captured_at="2026-09-16",
        ),
        _artifact_profile(
            model_key="qwen38-2.4t-a95b",
            precision_key="fp8",
            label="Official FP8",
            source_repo="Qwen/Qwen3.8-2.4T-A95B-FP8",
            source_revision="d2dc35658bcf77e66643428cb52e774cc3b5bd29",
            total_weight_bytes=2_495_773_699_840,
            storage_format_counts={"BF16": 49_590_974_336, "F8_E4M3": 2_396_591_751_168},
            compute_precision_shares={"fp8": 0.98, "bf16": 0.02},
            quantized=("transformer linear weights FP8",),
            retained=("embeddings, norms, routers, and excluded tensors BF16",),
            quant_algo="official block FP8",
            notes="Exact official FP8 shard inventory; 2.496 TB of indexed tensor data.",
        ),
        _artifact_profile(
            model_key="qwen38-2.4t-a95b",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/Qwen3.8-2.4T-A95B-NVFP4",
            source_revision="049fa3b549c6d0cbca8355dc7e5d73585e41d2d0",
            total_weight_bytes=1_444_420_107_432,
            storage_format_counts={
                "BF16": 35_470_849_920,
                "U8": 1_185_410_973_696,
                # FP8 projections and NVFP4 block scales respectively.
                "F8_E4M3": 39_889_928_192 + 148_176_371_712,
                "F32": 283_498,
            },
            captured_at="2026-12-18",
            compute_precision_shares={"nvfp4": 0.88, "fp8": 0.10, "bf16": 0.02},
            quantized=("MoE experts NVFP4", "attention and GDN projections FP8"),
            retained=("embeddings, norms, routers, and MTP tensors BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact 200-shard artifact footprint; optional NVFP4 KV is not selected by this FP8-KV profile.",
        ),
        _artifact_profile(
            model_key="qwen38-flash-next",
            precision_key="fp8",
            label="Official FP8",
            source_repo="Qwen/Qwen3.8-Flash-Next-FP8",
            source_revision="236dfdf285828023ca3bcd3f37366c58a3469b13",
            total_weight_bytes=185_502_232_570,
            captured_at="2026-12-18",
            storage_format_counts={
                "BF16": 5_487_198_064 + 7_526_401,
                "F8_E4M3": 174_512_783_360,
                "I64": 35,
            },
            compute_precision_shares={"fp8": 0.97, "bf16": 0.03},
            quantized=("main, N-gram embedding, and supported linear tensors FP8",),
            retained=("excluded tensors BF16",),
            quant_algo="official block FP8",
            scheme=QuantizationScheme("E4M3", (128, 128), "BF16"),
            notes="Exact official FP8 inventory, including the 51B N-gram table and bundled MTP tensors.",
        ),
        _artifact_profile(
            model_key="qwen38-flash-next",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/Qwen3.8-Flash-Next-NVFP4",
            source_revision="fc694b54fb0174e0913e6adf86691ef85a4ead47",
            total_weight_bytes=132_639_846_394,
            compute_precision_shares={"nvfp4": 0.68, "fp8": 0.12, "bf16": 0.20},
            quantized=(
                "main routed experts NVFP4",
                "MTP routed experts and PLE N-gram tensors FP8",
            ),
            retained=("attention, shared experts, embeddings, norms, and excluded tensors BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact indexed artifact footprint including conditional N-gram and MTP storage; compute-format shares follow the published tensor-role policy and are not benchmark-derived.",
            captured_at="2026-09-16",
        ),
        _artifact_profile(
            model_key="muse-glimmer-30b",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/Muse-Glimmer-30B-NVFP4",
            source_revision="47818374517751c48c55cde2621594926b1888b6",
            total_weight_bytes=24_669_346_036,
            compute_precision_shares={"nvfp4": 0.72, "fp8": 0.08, "bf16": 0.20},
            quantized=(
                "language MLP and supported linear weights NVFP4",
                "selected projections FP8",
            ),
            retained=("vision encoder, attention-sensitive tensors, embeddings, and norms BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact indexed artifact footprint; the mixed compute shares conservatively retain the multimodal and attention-sensitive islands.",
            captured_at="2026-09-16",
        ),
        (
            ("deepseek-v4.1-flash", "mxfp4"),
            QuantizationProfile(
                precision_key="mxfp4",
                label="Native MXFP4/FP8",
                source_repo="deepseek-ai/DeepSeek-V4.1-Flash-1017",
                source_revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
                source_downloads=0,
                captured_at="2026-09-10",
                source_kind="exact",
                quant_algo="native mixed MXFP4/FP8",
                kv_cache_format="FP4 global + FP8 SWA (fixed runtime layout)",
                kv_cache_bytes_per_elem=1.0,
                group_size=32,
                storage_format_counts={},
                # 40 * 6 * 3 * 5120 * 2304 = 8.493B active routed weights.
                # Remaining active operators conservatively charged as BF16.
                compute_precision_shares={"mxfp4": 0.5308416, "bf16": 0.4691584},
                quantized=("routed experts MXFP4", "dense projections and Engram FP8"),
                retained=("BF16 exclusions; bundled DSpark and vision tensors",),
                total_weight_bytes_override=510_286_023_000,
                active_weight_bytes_per_param_override=0.5308416 * 0.53125 + 0.4691584 * 2,
                notes="Exact indexed storage including Engram, vision and DSpark. Compute shares and active traffic are conservative geometry-derived proxies, not benchmarks; non-routed active work is charged at BF16. Engram tables occupy system RAM; their 202.758 GB is subtracted only for GPU residency, preserving full checkpoint storage. DSpark speedup is uncalibrated and disabled.",
            ),
        ),
        _artifact_profile(
            model_key="deepseek-v4-pro",
            precision_key="mxfp4",
            label="Native MXFP4/FP8",
            source_repo="deepseek-ai/DeepSeek-V4-Pro-0813",
            source_revision="72e1d3230f6c080a530b0a1d46f8eb4602340597",
            total_weight_bytes=892_727_580_904,
            compute_precision_shares={"mxfp4": 0.85, "fp8": 0.14, "bf16": 0.01},
            quantized=("routed experts MXFP4", "attention and shared-expert projections FP8"),
            retained=("norms, embeddings, and excluded tensors BF16",),
            quant_algo="native mixed MXFP4/FP8",
            group_size=32,
            notes="Exact 0813 indexed checkpoint footprint; bundled DSpark tensors remain part of resident storage.",
        ),
        _artifact_profile(
            model_key="deepseek-v4-flash",
            precision_key="mxfp4",
            label="Native MXFP4/FP8",
            source_repo="deepseek-ai/DeepSeek-V4-Flash-0731",
            source_revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062",
            total_weight_bytes=166_878_536_440,
            compute_precision_shares={"mxfp4": 0.84, "fp8": 0.15, "bf16": 0.01},
            quantized=("routed experts MXFP4", "supported dense projections FP8"),
            retained=(
                "attention, norms, embeddings, and DSpark exclusions at published higher precision",
            ),
            quant_algo="native mixed MXFP4/FP8",
            group_size=32,
            notes="Exact 0731 indexed checkpoint footprint.",
        ),
        _artifact_profile(
            model_key="deepseek-v4-pro",
            precision_key="nvfp4",
            label="NVIDIA NVFP4 compatibility",
            source_repo="nvidia/DeepSeek-V4-Pro-0813-NVFP4",
            source_revision="a6ed51e09c9f9ae455c424cc7b83a322d6744485",
            total_weight_bytes=941_084_273_896,
            captured_at="2026-12-18",
            storage_evidence="Tensor payload from 66 converted shards minus safetensors headers.",
            compute_precision_shares={"nvfp4": 0.85, "fp8": 0.14, "bf16": 0.01},
            quantized=("routed MoE operators NVFP4",),
            retained=("attention, shared experts, head, and DSpark unquantized",),
            quant_algo="NVIDIA MXFP4-to-NVFP4 compatibility cast",
            group_size=16,
            notes="Includes converted NVFP4 scale storage. Residency assumes packed tensors. Kernel repacking and loading workspace are unmeasured.",
        ),
        _artifact_profile(
            model_key="deepseek-v4-flash",
            precision_key="nvfp4",
            label="NVIDIA NVFP4 compatibility",
            source_repo="nvidia/DeepSeek-V4-Flash-0731-NVFP4",
            source_revision="f1caa71142bd0be02f728c79f75042ac1e461579",
            total_weight_bytes=175_535_844_088,
            captured_at="2026-12-18",
            storage_evidence="Tensor payload from 48 converted shards minus safetensors headers.",
            compute_precision_shares={"nvfp4": 0.84, "fp8": 0.15, "bf16": 0.01},
            quantized=("routed experts losslessly cast from MXFP4 to NVFP4",),
            retained=("DSpark and unsupported tensors at source precision",),
            quant_algo="NVIDIA MXFP4-to-NVFP4 compatibility cast",
            group_size=16,
            notes="Includes converted NVFP4 scale storage. Residency assumes packed tensors. Kernel repacking and loading workspace are unmeasured.",
        ),
        _artifact_profile(
            model_key="kimi-k3",
            precision_key="nvfp4",
            label="NVIDIA NVFP4 compatibility",
            source_repo="nvidia/Kimi-K3-NVFP4",
            source_revision="b2428a0b83a8b712ff2e1a8448a103d4175341f1",
            total_weight_bytes=1_609_777_087_808,
            compute_precision_shares={"nvfp4": 0.47, "fp8": 0.18, "bf16": 0.35},
            quantized=("routed experts NVFP4", "supported KDA/MLA projections block FP8"),
            retained=(
                "latent/shared experts, routers, towers, and unsupported tensors higher precision",
            ),
            quant_algo="NVIDIA mixed NVFP4/FP8 compatibility",
            group_size=16,
            notes="Validated at 196,608 tokens on 8×B300. This Blackwell alternative is larger than Kimi's native MXFP4 artifact and is not listed as a smaller quant.",
        ),
        _artifact_profile(
            model_key="nemotron35-lightning",
            precision_key="nvfp4",
            label="NVIDIA NVFP4 QAD",
            source_repo="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
            source_revision="cc84af2fe71647d87f4486c064f320e1e7535243",
            total_weight_bytes=21_559_589_596,
            compute_precision_shares={"nvfp4": 0.74, "fp8": 0.12, "bf16": 0.14},
            quantized=("MoE/shared/head and Mamba linears NVFP4/FP8",),
            retained=(
                "attention projections, embeddings, routers, norms, convolutions, and MTP BF16",
            ),
            quant_algo="NVIDIA QAD four_over_six NVFP4",
            group_size=16,
            notes="Exact 52-shard QAD artifact; NVIDIA reports 98.97% median score recovery versus BF16.",
        ),
        _artifact_profile(
            model_key="glm53f",
            precision_key="fp8",
            label="Native block FP8",
            source_repo="zai-org/GLM-5.3-Flash",
            source_revision="c54b8d14c81437589ce7db2bece34f157bd90203",
            total_weight_bytes=320_833_372_408,
            compute_precision_shares={"fp8": 0.96, "bf16": 0.04},
            quantized=("most language weights block FP8",),
            retained=("6.93B BF16 parameters and small FP32 islands",),
            quant_algo="native block FP8",
            notes="Exact base-model safetensors inventory; the optional next-token module is charged separately when native MTP is enabled.",
        ),
        _artifact_profile(
            model_key="glm53f",
            precision_key="nvfp4",
            label="NVIDIA NVFP4",
            source_repo="nvidia/GLM-5.3-Flash-NVFP4",
            source_revision="09b04e5e74bca08ca8549fc736d4cdd8624bfde3",
            total_weight_bytes=204_419_110_596,
            compute_precision_shares={"nvfp4": 0.78, "fp8": 0.10, "bf16": 0.12},
            quantized=(
                "MoE and supported language linear weights NVFP4",
                "selected projections FP8",
            ),
            retained=("attention, embeddings, routers, norms, and excluded tensors BF16",),
            quant_algo="NVIDIA mixed NVFP4/FP8",
            group_size=16,
            notes="Exact indexed artifact footprint; compute-format shares are conservative tensor-role proxies pending full header classification.",
            captured_at="2026-09-16",
        ),
        _nvfp4_profile(
            model_key="g31",
            source_repo="nvidia/Gemma-4-31B-IT-NVFP4",
            source_revision="e5ef03afa233c35cb000323ff098d4291e1dd07c",
            source_downloads=2_281_570,
            storage_format_counts={
                "BF16": 10_464_098_156,
                "U8": 10_404_495_360,
                "F8_E4M3": 1_300_561_920,
                "F32": 360,
            },
            compute_precision_shares={"nvfp4": 0.62, "bf16": 0.38},
            quantized=("language MLP weights: packed FP4 payload + FP8 scales",),
            retained=(
                "language self-attention BF16",
                "embeddings BF16",
                "vision tower BF16",
                "lm_head BF16",
            ),
            notes="HF quant config excludes every language self-attention block, the vision tower, embed_vision, and lm_head.",
        ),
        _nvfp4_profile(
            model_key="g26",
            source_repo="nvidia/Gemma-4-26B-A4B-NVFP4",
            source_revision="a19cfe00be84568a6867111c9a68c9c44fdcffe6",
            source_downloads=923_412,
            storage_format_counts={
                "BF16": 2_967_950_926,
                "U8": 11_418_992_640,
                "F8_E4M3": 1_427_374_080,
            },
            compute_precision_shares={"nvfp4": 0.72, "bf16": 0.28},
            quantized=("later language MoE/MLP tensors: packed FP4 payload + FP8 scales",),
            retained=(
                "early language layers BF16",
                "routers BF16",
                "vision tower BF16",
                "lm_head BF16",
            ),
            notes="HF quant config excludes language layers 0-29 plus routers/self-attention, vision tower, embed_vision, and lm_head.",
        ),
        _nvfp4_profile(
            model_key="q35",
            source_repo="txn545/Qwen3.5-35B-A3B-NVFP4",
            source_revision="63ffbd1d5ca18043b67ea5302238afe3929fddb2",
            source_downloads=26_399,
            storage_format_counts={
                "F32": 61_700,
                "BF16": 3_613_738_864,
                "F8_E4M3": 2_021_130_240,
                "U8": 16_169_041_920,
            },
            compute_precision_shares={"nvfp4": 0.82, "bf16": 0.18},
            quantized=(
                "MoE expert weights: packed FP4 payload + FP8 scales",
                "selected self-attention layers",
            ),
            retained=(
                "linear attention BF16",
                "router gates BF16",
                "embeddings BF16",
                "vision modules BF16",
                "lm_head BF16",
            ),
            notes="Top exact Qwen3.5-35B-A3B NVFP4 artifact by HF downloads when captured.",
        ),
        _nvfp4_profile(
            model_key="q122",
            source_repo="Sehyo/Qwen3.5-122B-A10B-NVFP4",
            source_revision="56a6bdda33285ba2d5688e4f71f6c714649497b4",
            source_downloads=198_104,
            storage_format_counts={
                "F32": 74_112,
                "BF16": 7_725_676_784,
                "F8_E4M3": 7_335_051_264,
                "U8": 58_680_410_112,
            },
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("Linear MoE/expert tensors: packed FP4 payload + FP8 scales",),
            retained=(
                "linear attention BF16",
                "router gates BF16",
                "visual modules BF16",
                "lm_head BF16",
            ),
            notes="Recipe targets Linear and ignores lm_head, router gates, shared expert gates, linear attention, and visual modules.",
        ),
        _nvfp4_profile(
            model_key="q397",
            source_repo="Sehyo/Qwen3.5-122B-A10B-NVFP4",
            source_revision="56a6bdda33285ba2d5688e4f71f6c714649497b4",
            source_downloads=198_104,
            source_kind="family",
            total_weight_bytes_override=265_101_993_628,
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("Qwen3.5 MoE Linear tensors by family proxy",),
            retained=(
                "linear attention BF16",
                "router gates BF16",
                "visual modules BF16",
                "lm_head BF16",
            ),
            notes="Family proxy until the larger Qwen3.5-397B safetensors headers are captured locally.",
        ),
        (
            ("kimi-k3", "mxfp4"),
            QuantizationProfile(
                precision_key="mxfp4",
                label="MXFP4",
                source_repo="moonshotai/Kimi-K3",
                source_revision="9f62e4e9fffbd0a83ddd60e1c209d828994b3569",
                source_downloads=2_850,
                captured_at="2026-07-27",
                source_kind="exact",
                quant_algo="native MXFP4 QAT",
                kv_cache_format="FP8",
                kv_cache_bytes_per_elem=1.0,
                group_size=32,
                storage_format_counts={},
                # The report's 104.2B active count includes 48.62B active routed-
                # expert parameters; the remaining attention, latent projections,
                # shared experts, routers, and dense layer stay in BF16.
                compute_precision_shares={
                    "mxfp4": 0.466606256890595,
                    "bf16": 0.533393743109405,
                },
                quantized=(
                    "92 layers of routed MoE expert weights in MXFP4 with MXFP8 activations",
                ),
                retained=(
                    "attention and Block AttnRes projections BF16",
                    "latent MoE projections, shared experts, and routers BF16",
                    "dense layer, embeddings, MoonViT-V2, projector, and lm_head BF16",
                ),
                # Exact aggregate from the release's 96-shard safetensors index.
                total_weight_bytes_override=1_560_860_324_864,
                # Derived from the exact routed-expert geometry and the release
                # artifact: active experts use 0.53125 B/param; all other active
                # weights average 1.998 B/param.
                active_weight_bytes_per_param_override=1.313609348872837,
                notes=(
                    "Exact 96-shard release footprint. Only routed expert weights are MXFP4; "
                    "all non-expert components remain in higher precision per the technical report."
                ),
            ),
        ),
        (
            ("kimi-k3.1-pro", "mxfp4"),
            QuantizationProfile(
                precision_key="mxfp4",
                label="MXFP4",
                source_repo="moonshotai/Kimi-K3.1-Pro",
                source_revision="6d0a0202956796543364d666ab19c6ad1a494ee1",
                source_downloads=797,
                captured_at="2026-11-04",
                source_kind="exact",
                quant_algo="native MXFP4 QAT",
                kv_cache_format="FP8",
                kv_cache_bytes_per_elem=1.0,
                group_size=32,
                storage_format_counts={},
                # 92 MoE layers × 16 active experts × 3 matrices × 3584 × 3072
                # divided by the vendor's rounded 104B active parameter count.
                compute_precision_shares={
                    "mxfp4": 0.4675035766153846,
                    "bf16": 0.5324964233846154,
                },
                quantized=("92 layers of routed MoE expert weights MXFP4",),
                retained=(
                    "KDA, gated DSA/indexer, and Block AttnRes higher precision",
                    "latent/shared experts, routers, dense layer and multimodal tower higher precision",
                ),
                total_weight_bytes_override=1_561_217_377_280,
                active_weight_bytes_per_param_override=1.313354121846154,
                notes=(
                    "Exact 96-shard checkpoint footprint. Active traffic is an estimate: "
                    "0.53125 bytes per routed-expert parameter (MXFP4 + group-32 scales), "
                    "remaining active parameters conservatively BF16. "
                    "104B active is vendor-rounded. DSA index cache is separately FP8."
                ),
            ),
        ),
        _nvfp4_profile(
            model_key="k25",
            source_repo="nvidia/Kimi-K2.5-NVFP4",
            source_revision="0fd0a5e6879298d3476e3b61852a79792a35ae3d",
            source_downloads=1_227_250,
            total_weight_bytes_override=590_850_735_131,
            compute_precision_shares={"nvfp4": 0.80, "fp8": 0.10, "bf16": 0.10},
            quantized=("MoE experts NVFP4", "selected dense projections FP8"),
            retained=("self-attention BF16", "vision/projector modules BF16", "lm_head BF16"),
            notes="HF quant config is mixed precision with NVFP4 experts and FP8 dense projections; bytes use repository storage.",
        ),
        _nvfp4_profile(
            model_key="inkling",
            source_repo="thinkingmachines/Inkling-NVFP4",
            source_revision="d11961f515e883e37796edb9dd6ec1bf0e0e8212",
            source_downloads=4,
            storage_format_counts={
                "I64": 378,
                "F32": 48_704,
                "BF16": 39_160_185_992,
                "F8_E4M3": 57_076_088_832,
                "U8": 456_608_710_656,
            },
            compute_precision_shares={"nvfp4": 0.82, "fp8": 0.10, "bf16": 0.08},
            quantized=("MoE/feed-forward tensors: packed NVFP4 payload + FP8 scales",),
            retained=(
                "attention and SConv tensors BF16/FP8",
                "routers BF16",
                "multimodal towers BF16",
                "lm_head BF16",
            ),
            notes="Exact base-checkpoint repository storage; excludes the optional 10.5 GB MTP drafter artifact.",
        ),
        _nvfp4_profile(
            model_key="minimax25",
            source_repo="nvidia/MiniMax-M2.5-NVFP4",
            source_revision="b6220d658389629b9d507d4b2bb314f41fea7898",
            source_downloads=137_435,
            storage_format_counts={
                "BF16": 1_278_796_288,
                "F32": 2_730_491_904,
                "F8_E4M3": 14_042_529_792,
                "U8": 112_340_238_336,
            },
            compute_precision_shares={"nvfp4": 0.86, "bf16": 0.14},
            quantized=("MoE/feed-forward weights: packed FP4 payload + FP8 scales",),
            retained=("self-attention BF16", "MoE gates BF16", "lm_head BF16"),
        ),
        _nvfp4_profile(
            model_key="minimax27",
            source_repo="nvidia/MiniMax-M2.7-NVFP4",
            source_revision="e79701cb1f9dce8fe5395b9ed2b20170beebecde",
            source_downloads=195_984,
            storage_format_counts={
                "BF16": 1_278_796_288,
                "F32": 2_730_491_904,
                "F8_E4M3": 14_042_529_792,
                "U8": 112_340_238_336,
            },
            compute_precision_shares={"nvfp4": 0.86, "bf16": 0.14},
            quantized=("MoE/feed-forward weights: packed FP4 payload + FP8 scales",),
            retained=("self-attention BF16", "MoE gates BF16", "lm_head BF16"),
        ),
        _nvfp4_profile(
            model_key="minimax3",
            source_repo="nvidia/MiniMax-M3-NVFP4",
            source_revision="901464083161bf8612a29ff7ad29914cd4ab4a85",
            source_downloads=0,
            total_weight_bytes_override=250_103_762_320,
            compute_precision_shares={"nvfp4": 0.86, "bf16": 0.14},
            quantized=("MoE/feed-forward weights: packed FP4 payload + FP8 scales",),
            retained=(
                "attention, routing-sensitive tensors, embeddings, multimodal modules, and lm_head in higher precision",
            ),
            notes="Exact 88-shard official artifact footprint. The 86/14 compute split is a MiniMax-family planning proxy pending tensor-header classification.",
            captured_at="2026-06-26",
        ),
        _nvfp4_profile(
            model_key="nvidia-nemotron-3-embed-1b",
            source_repo="nvidia/Nemotron-3-Embed-1B-NVFP4",
            source_revision="c01600056187dba44bd712346cedb1e57fa50220",
            source_downloads=0,
            total_weight_bytes_override=1_027_789_672,
            compute_precision_shares={"nvfp4": 1.0},
            quantized=("encoder linear weights: packed NVFP4 payload + FP8 scales",),
            retained=(
                "normalization, embedding, and pooling-sensitive tensors in higher precision",
            ),
            notes="Exact official artifact footprint captured from the safetensors index; download count was not used as provenance.",
            captured_at="2026-07-16",
        ),
        _nvfp4_profile(
            model_key="nem3s",
            source_repo="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
            source_revision="4f0cf9daaeb7a4d5e23f80a00e7ed15f0e03caf6",
            source_downloads=1_017_905,
            storage_format_counts={
                "F32": 20_992,
                "BF16": 6_020_553_728,
                "F8_E4M3": 11_873_353_728,
                "U8": 56_382_455_808,
            },
            compute_precision_shares={"nvfp4": 0.82, "fp8": 0.08, "bf16": 0.10},
            quantized=("latent-MoE experts NVFP4", "some dense mixer projections FP8"),
            retained=("attention and routing-sensitive tensors BF16",),
            notes="HF quant config is mixed precision and KV cache FP8.",
        ),
        _nvfp4_profile(
            model_key="nem3n",
            source_repo="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4",
            source_revision="ce1b118ae66ec705d02c241525192832eb045fd3",
            source_downloads=532_640,
            storage_format_counts={
                "F32": 7_916_416,
                "BF16": 1_078_212_032,
                "F8_E4M3": 1_905_738_240,
                "U8": 15_245_905_920,
            },
            compute_precision_shares={"nvfp4": 0.82, "bf16": 0.18},
            quantized=("latent-MoE experts NVFP4",),
            retained=("routing-sensitive and attention tensors BF16",),
        ),
        _nvfp4_profile(
            model_key="nem3no",
            source_repo="nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4",
            source_revision="dc5f0b0bfddf8b6e0f5891475be9af05b80126fe",
            source_downloads=1_281_803,
            storage_format_counts={
                "F32": 7_916_416,
                "BF16": 2_217_567_168,
                "F8_E4M3": 3_251_232_768,
                "U8": 14_687_404_032,
            },
            compute_precision_shares={"nvfp4": 0.76, "bf16": 0.24},
            quantized=("language latent-MoE experts NVFP4",),
            retained=(
                "omni/multimodal towers BF16",
                "routing-sensitive and attention tensors BF16",
            ),
        ),
        _nvfp4_profile(
            model_key="glm5",
            source_repo="nvidia/GLM-5-NVFP4",
            source_revision="dc54ff55a7e9e71b85db953d8bc22eca894b44c6",
            source_downloads=107_715,
            storage_format_counts={
                "BF16": 25_577_755_904,
                "U8": 364_143_181_824,
                "F8_E4M3": 45_517_897_728,
                "F32": 19_456,
            },
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("GLM MoE expert tensors NVFP4",),
            retained=("dense/routing-sensitive tensors BF16",),
        ),
        _nvfp4_profile(
            model_key="glm51",
            source_repo="nvidia/GLM-5-NVFP4",
            source_revision="dc54ff55a7e9e71b85db953d8bc22eca894b44c6",
            source_downloads=107_715,
            source_kind="family",
            storage_format_counts={
                "BF16": 25_577_755_904,
                "U8": 364_143_181_824,
                "F8_E4M3": 45_517_897_728,
                "F32": 19_456,
            },
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("GLM MoE expert tensors NVFP4 by family proxy",),
            retained=("dense/routing-sensitive tensors BF16",),
        ),
        _nvfp4_profile(
            model_key="glm52",
            source_repo="nvidia/GLM-5-NVFP4",
            source_revision="dc54ff55a7e9e71b85db953d8bc22eca894b44c6",
            source_downloads=107_715,
            source_kind="family",
            storage_format_counts={
                "BF16": 25_577_755_904,
                "U8": 364_143_181_824,
                "F8_E4M3": 45_517_897_728,
                "F32": 19_456,
            },
            compute_precision_shares={"nvfp4": 0.84, "bf16": 0.16},
            quantized=("GLM-5 expert tensors NVFP4 by family proxy",),
            retained=("IndexShare/MTP and routing-sensitive tensors BF16",),
        ),
    ]
)

# Retired artifact data stays recoverable with the retirement record, but cannot
# leak into current placement, UI, or source-quality checks.
ARCHIVED_QUANTIZATION_PROFILES = {
    key: profile
    for key, profile in MODEL_QUANTIZATION_PROFILES.items()
    if key[0] in ARCHIVED_MODELS
}

# Exact released artifacts captured 2026-10-17. Storage and compute formats
# are deliberately separate; custom-kernel performance remains a proxy.
MODEL_QUANTIZATION_PROFILES.update(
    dict(
        [
            _artifact_profile(
                model_key="beam-1.0-501b-a23b",
                precision_key="bf16",
                label="Official BF16",
                source_repo="reflection/Beam-1.0-501B-A23B",
                source_revision="78f8f654d40a40919b8e9954b40dd879ecb9a692",
                total_weight_bytes=1002663700352,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed storage. Compute shares are conservative tensor-role proxies, not measured throughput.",
                quant_algo="Official BF16",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="beam-1.0-501b-a23b",
                precision_key="fp8",
                label="Official FP8",
                source_repo="reflection/Beam-1.0-501B-A23B-FP8",
                source_revision="077872da1757aa43e0330ab924b834825c54ecbc",
                total_weight_bytes=503276437376,
                compute_precision_shares={"fp8": 0.97, "bf16": 0.03},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed storage. Compute shares are conservative tensor-role proxies, not measured throughput.",
                quant_algo="Official FP8",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="beam-1.0-501b-a23b",
                precision_key="nvfp4",
                label="Official NVFP4",
                source_repo="reflection/Beam-1.0-501B-A23B-NVFP4",
                source_revision="3bd1dccf13c8f7aa3d6732c5aaa48ba107a2c086",
                total_weight_bytes=293616910208,
                compute_precision_shares={"nvfp4": 0.92, "bf16": 0.08},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed storage. Compute shares are conservative tensor-role proxies, not measured throughput.",
                quant_algo="Official NVFP4",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="mimo-v2.6-flash-rl",
                precision_key="mxfp4",
                label="Official mixed MXFP4",
                source_repo="XiaomiMiMo/MiMo-V2.6-Flash-RL",
                source_revision="dcd3fd83fb181622fbc606fbb1709901982a62c2",
                total_weight_bytes=172923364096,
                compute_precision_shares={"mxfp4": 0.85, "fp8": 0.1, "bf16": 0.05},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact checkpoint index includes packed weights/scales, retained tensors, modality modules and draft tensors. Compute shares are explicit uncalibrated proxies.",
                quant_algo="Official mixed MXFP4",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="mimo-v2.6-pro-rl",
                precision_key="mxfp4",
                label="Official mixed MXFP4",
                source_repo="XiaomiMiMo/MiMo-V2.6-Pro-RL",
                source_revision="b61f21852680ee02a29e946e18cf8697f4844061",
                total_weight_bytes=566027990784,
                compute_precision_shares={"mxfp4": 0.85, "fp8": 0.1, "bf16": 0.05},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact checkpoint index includes packed weights/scales, retained tensors, modality modules and draft tensors. Compute shares are explicit uncalibrated proxies.",
                quant_algo="Official mixed MXFP4",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="mimo-v2.6-distill-qwen-9b",
                precision_key="bf16",
                label="Official BF16",
                source_repo="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
                source_revision="2367e865d009c13ac81713a2878291d33ab28177",
                total_weight_bytes=18819627488,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="",
                quant_algo="Official BF16",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="nemotron35-super-vl",
                precision_key="bf16",
                label="Official BF16",
                source_repo="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
                source_revision="1f8953f7f0935358e3605150d22bc15df062061c",
                total_weight_bytes=248906833960,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact indexed resident bytes including modality modules and retained tensors. Canonical bf16 compute proxy; IQ2 is not an FP4 tensor-core format.",
                quant_algo="Official BF16",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="nemotron35-bolt-74b",
                precision_key="bf16",
                label="Official IQ2 + BF16 vision",
                source_repo="nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB",
                source_revision="c6cc2e8ffa353403213d6b9b18aaf8eb684d705a",
                total_weight_bytes=24079678824,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact resident payload including modality tensors. IQ2 traffic uses a proportional 9B/74B estimate because layer-specific routing is unavailable. BF16 is the compute proxy.",
                quant_algo="Official IQ2 + BF16 vision",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
                scheme=QuantizationScheme("IQ2", (), "checkpoint-specific mixed scales"),
            ),
            _artifact_profile(
                model_key="muse-spark-open-816b-a42b",
                precision_key="bf16",
                label="Official BF16",
                source_repo="meta-models/Muse-Spark-Open-816B-A42B",
                source_revision="0fb02478b02565b2ce7fc57e6051c91172774ac9",
                total_weight_bytes=1644333137920,
                compute_precision_shares={"bf16": 1.0},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact public Hub dtype counts including FP32 tensors; checkpoint config is gated. Full-global KV proxy.",
                quant_algo="Official BF16",
                kv_cache_format="BF16",
                captured_at="2026-10-17",
            ),
            _artifact_profile(
                model_key="muse-spark-open-816b-a42b",
                precision_key="nvfp4",
                label="Official NVFP4",
                source_repo="meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
                source_revision="4239e4db19376904f2e82c167e78f70abb5455fe",
                total_weight_bytes=533010718720,
                compute_precision_shares={"nvfp4": 0.85, "bf16": 0.15},
                quantized=("Released checkpoint storage; see source notes.",),
                retained=(
                    "Non-quantized tensors and modality components included in artifact total.",
                ),
                notes="Exact public Hub physical dtype counts include packed payloads, scales, retained BF16 and FP32 tensors; compute shares are conservative proxies.",
                quant_algo="Official NVFP4",
                kv_cache_format="FP8",
                captured_at="2026-10-17",
            ),
        ]
    )
)

MODEL_QUANTIZATION_PROFILES = {
    key: profile
    for key, profile in MODEL_QUANTIZATION_PROFILES.items()
    if key[0] not in ARCHIVED_MODELS
}


MODEL_QUANTIZATION_PROFILES = {
    key: replace(profile, active_traffic_evidence="geometry-derived mixed active-weight estimate")
    if profile.active_weight_bytes_per_param_override is not None
    else profile
    for key, profile in MODEL_QUANTIZATION_PROFILES.items()
}

MODEL_ARTIFACT_PROFILES = {
    (model_key, profile.artifact_id): profile
    for (model_key, _precision), profile in MODEL_QUANTIZATION_PROFILES.items()
}


def bonsai_gguf_packs(
    key: str,
    repo: str,
    revision: str,
    language_bytes: int,
    projector_bytes: int,
    *,
    original_includes_vision: bool,
) -> tuple[QuantizationProfile, QuantizationProfile]:
    """The bare pin originally meant both files for Bonsai 2, language only for 2.5."""
    _, base = _artifact_profile(
        model_key=key,
        precision_key="bf16",
        label="Ternary PTQ1_0 text",
        source_repo=repo,
        source_revision=revision,
        total_weight_bytes=language_bytes,
        compute_precision_shares={"bf16": 1.0},
        quantized=("PTQ1_0 language weights",),
        retained=("FP32 state tensors and group scales",),
        notes="PTQ1_0.gguf only. Select the Q8 vision pack for images. Optional drafts excluded.",
        quant_algo="Ternary PTQ1_0",
        kv_cache_format="BF16",
        captured_at="2026-12-18",
        container="gguf",
        scheme=QuantizationScheme("TERNARY PTQ1_0", (128,), "FP16 group scales"),
        storage_evidence="Exact PTQ1_0 GGUF file bytes including headers",
    )
    runtime = f"https://huggingface.co/{repo}/blob/{revision}/README.md"
    text = replace(
        base,
        artifact_variant="PTQ1_0" if original_includes_vision else "",
        vision_projector_bytes=0,
        runtime_evidence=runtime,
    )
    vision = replace(
        base,
        artifact_variant="" if original_includes_vision else "PTQ1_0+mmproj-Q8_0",
        label="Ternary PTQ1_0 + Q8 vision",
        total_weight_bytes_override=language_bytes + projector_bytes,
        vision_projector_bytes=projector_bytes,
        active_traffic_evidence="Language GGUF as a text traffic proxy. Image encoding excluded.",
        quantized=(*base.quantized, "Q8_0 vision projector"),
        notes=f"PTQ1_0.gguf plus mmproj-Q8_0.gguf ({projector_bytes:,} bytes) for images. Optional drafts excluded.",
        storage_evidence="Exact PTQ1_0 and Q8_0 vision GGUF file bytes including headers",
        runtime_evidence=runtime,
    )
    return text, vision


# Immutable Hub file metadata checked 2026-12-18. Each projector is an
# independent file. The original, vision-loaded pins remain selectable.
for _key, _language, _projector in (
    ("ternary-bonsai-2-2b", 429_183_456, 364_664_352),
    ("ternary-bonsai-2-4b", 949_549_920, 366_894_624),
    ("ternary-bonsai-2-9b", 1_997_486_976, 624_229_664),
    ("ternary-bonsai-2-27b", 5_946_648_928, 629_246_976),
):
    _source = OPEN_MODEL_ARCHITECTURE_SOURCES[_key]
    _text, _vision = bonsai_gguf_packs(
        _key,
        _source.repository.removeprefix("https://huggingface.co/"),
        _source.revision,
        _language,
        _projector,
        original_includes_vision=True,
    )
    MODEL_QUANTIZATION_PROFILES[_key, "bf16"] = _text
    MODEL_ARTIFACT_PROFILES[_key, _text.artifact_id] = _text
    MODEL_ARTIFACT_PROFILES[_key, _vision.artifact_id] = _vision


def get_quantization_profile(model_key: str, prec: str) -> QuantizationProfile | None:
    return MODEL_QUANTIZATION_PROFILES.get((model_key, normalize_precision(prec)))
