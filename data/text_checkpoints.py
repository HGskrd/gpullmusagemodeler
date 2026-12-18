"""Text checkpoint inventories reviewed 2026-12-18.

Revisions are in model_sources.py unless the artifact differs from the architecture
source. Safetensors counts describe physical tensor payloads, excluding file headers.
Only identified optional tensors are omitted from target-only GPU residency.
"""

from dataclasses import replace

from .model_class import Model
from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES, ModelArchitectureSource
from .specs import QuantizationProfile, QuantizationScheme, _storage_bytes

CAPTURED = "2026-12-18"

# File bytes include ZIP framing. Tensor shapes from data.pkl and the ZIP storage
# directory agree except for 16 and 64 padding elements in the 2.9B and 13.3B files.
_RWKV = (
    (
        "rwkv7-g1d-01b",
        "rwkv7-g1d-0.1b-20260129-ctx8192.pth",
        "297897094a297914731a624d3baa489cb319a4f7",
        382_223_725,
        191_084_544,
    ),
    (
        "rwkv7-g1d-04b",
        "rwkv7-g1d-0.4b-20260210-ctx8192.pth",
        "297897094a297914731a624d3baa489cb319a4f7",
        901_776_749,
        450_834_432,
    ),
    (
        "rwkv7-g1f-15b",
        "rwkv7-g1f-1.5b-20260419-ctx8192.pth",
        "6e5baeea8a584241080bd4510e34c2aff8ab286f",
        3_055_445_693,
        1_527_668_736,
    ),
    (
        "rwkv7-g1f-29b",
        "rwkv7-g1f-2.9b-20260420-ctx8192.pth",
        "6e5baeea8a584241080bd4510e34c2aff8ab286f",
        5_896_275_005,
        2_948_065_280,
    ),
    (
        "rwkv7-g1g-72b",
        "rwkv7-g1g-7.2b-20260523-ctx8192.pth",
        "6d5762253b343eec6cfbf5ed62f872f30a4cd89c",
        14_400_007_869,
        7_199_932_416,
    ),
    (
        "rwkv7-g1g-133b",
        "rwkv7-g1g-13.3b-20260523-ctx8192.pth",
        "6d5762253b343eec6cfbf5ed62f872f30a4cd89c",
        26_540_868_485,
        13_270_298_624,
    ),
)

# BF16 parameters, FP32 parameters, optional next-token parameters and bytes.
# GLM layer N is outside the N target blocks. The GLM-4.6 mtp.safetensors
# omits the duplicate embedding and output projection present in 4.5 and 4.7.
_BF16_MOE = {
    "g26": (25_805_936_206, 0, 0, 0),
    "lfm2-24b-a2b": (23_843_659_008, 2_432, 0, 0),
    "lfm2.5-8b-a1b": (8_467_856_128, 704, 0, 0),
    "lfm2.5-24b-a2b": (23_971_585_280, 2_432, 0, 0),
    "qwen38-2.4t-a95b": (2_446_182_725_504, 0, 0, 0),
    "mellum2.1-12b-a2.5b-thinking": (12_149_923_072, 0, 0, 0),
    "q35": (35_951_817_904, 4_800, 844_640_768, 1_689_281_536),
    "glm45a": (110_468_818_944, 5_888, 3_616_573_568, 7_233_147_392),
    "glm45": (358_337_776_896, 14_400, 5_539_962_272, 11_079_924_864),
    "glm46": (356_785_884_416, 14_400, 3_988_069_792, 7_976_139_904),
    "glm47": (358_337_776_896, 14_400, 5_539_962_272, 11_079_924_864),
    "glm47f": (31_221_485_568, 3_008, 1_278_094_656, 2_556_189_440),
    "kimi-linear-48b": (49_122_599_168, 82_560, 0, 0),
    "inkling": (952_377_607_178, 16_448, 0, 0),
    "inkling-small-preview": (265_956_428_810, 10_280, 0, 0),
    "command-a-plus-05-2026": (218_750_277_872, 0, 0, 0),
    "north-mini-code-1-0": (30_484_303_872, 0, 0, 0),
    "minimax3": (426_993_800_960, 46_339_200, 0, 0),
    "nem3s": (123_611_012_096, 20_992, 2_942_325_248, 5_884_651_520),
    "nemotron35-lightning": (32_913_263_168, 3_072, 1_335_325_952, 2_670_652_160),
    "nem3no": (33_015_629_264, 2_950, 0, 0),
    "mx87": (46_702_792_704, 0, 0, 0),
    "zaya1-8b": (8_840_489_464, 0, 0, 0),
    "zaya1-74b-preview": (74_793_953_144, 1_500, 0, 0),
    "laguna-m1": (225_795_725_568, 0, 0, 0),
    "laguna-xs-2-1": (33_442_617_088, 0, 0, 0),
    "laguna-s-2-1": (117_561_977_600, 0, 0, 0),
    "hy-memory-30b-a3b": (30_064_719_872, 6_016, 0, 0),
}

# Full BF16 release, components outside the text path, untied input rows.
# Zero rows means the projection is tied or the config is gated. In the latter
# case retain the full table as a conservative bound on ordinary text reads.
_DENSE = {
    "l8": (8_030_261_248, 0, 0),
    "llama33-70b": (70_553_706_496, 0, 0),
    "g12": (11_959_730_224, 52_379_904, 0),
    "g31": (31_273_088_876, 575_743_536, 0),
    "lfm2-700m": (742_489_344, 0, 0),
    "lfm2.5-350m": (354_483_968, 0, 0),
    "lfm2.5-1.2b-instruct": (1_170_340_608, 0, 0),
    "lfm2.5-1.2b-thinking": (1_170_340_608, 0, 0),
    "lfm2.5-2.6b": (2_697_198_592, 0, 0),
    "lfm2.5-vl-3b": (3_123_483_888, 426_285_296, 0),
    "qwen38-27b": (27_781_427_952, 460_730_096 + 424_699_392, 248_320),
    "muse-glimmer-30b": (29_776_626_688, 1_921_845_760, 202_048),
    "command-r7b-12-2024": (8_028_033_024, 0, 0),
    **{
        f"tiny-aya-{variant}": (3_349_227_520, 0, 0)
        for variant in ("earth", "fire", "water", "global")
    },
    "mi7": (7_248_023_552, 0, 32_768),
    "cs22": (22_247_282_688, 0, 32_768),
    "ms32": (24_011_361_280, 438_958_080, 131_072),
    "granite42-3b": (3_659_737_600, 0, 100_352),
    "granite42-8b": (8_791_592_960, 0, 100_352),
    "granite42-30b": (29_276_770_304, 0, 100_352),
}

# Hub parameter inventories omit static activation and weight scales. These
# counts are from the physical model*.safetensors headers, excluding duplicate
# consolidated exports. Columns: E4M3, BF16 incl. scales, scales, vision, tied.
_MISTRAL_FP8 = {
    "n3": (3_026_190_336, 822_900_076, 364, 420_083_712, True),
    "n8": (7_415_529_472, 1_502_497_244, 476, 428_472_320, False),
    "n14": (12_163_481_600, 1_781_550_640, 560, 438_958_080, False),
    "dv24": (22_229_811_200, 1_781_550_640, 560, 438_958_080, False),
    "dv123": (121_802_588_160, 3_223_401_680, 1_232, 0, False),
    "mistral-medium-3.5": (121_802_588_160, 5_901_623_248, 1_232, 2_678_221_568, False),
    "ms4": (117_879_865_344, 1_521_452_608, 19_008, 428_472_320, False),
}


def _text_path(model: Model, params: int, untied_rows: int) -> Model:
    # Untied input embeddings are indexed, whereas the output projection is
    # read in full. A tied table already participates in that projection.
    active = params - untied_rows * model.hidden_size
    return replace(
        model,
        active_params=active,
        prefill_active_params=active,
        active_weight_params=active + (model.hidden_size if untied_rows else 0),
    )


def _inactive_experts(model: Model, moe_layers: int) -> int:
    """Untouched gate, up and down matrices for one routed position."""
    return (
        moe_layers
        * (model.moe_routed_experts - model.moe_active_experts)
        * 3
        * model.hidden_size
        * model.moe_intermediate_dim
    )


def _with_optional_mtp(model: Model, params: int, payload: int) -> Model:
    """A native MTP attachment restores the exact tensors omitted at load."""
    if not payload:
        return model
    return replace(
        model,
        speculative_profiles=tuple(
            replace(
                p,
                draft_params=params,
                active_params=min(p.active_params, params),
                exact_weight_bytes_by_precision=((model.native_precision_key, payload),),
            )
            if p.method == "mtp"
            else p
            for p in model.speculative_profiles
        ),
    )


def text_checkpoints(models: dict[str, Model]) -> dict[tuple[str, str], QuantizationProfile]:
    """Apply text-only budgets after modality variants have been constructed."""
    profiles: dict[tuple[str, str], QuantizationProfile] = {}

    def add(
        model: Model,
        counts: dict[str, int],
        note: str,
        *,
        label: str = "BF16",
        storage: str = "Pinned release tensor inventory",
        scheme: QuantizationScheme | None = None,
        source: ModelArchitectureSource | None = None,
        active_bytes: float = 0,
        inactive_bytes: float | None = None,
        shares: dict[str, float] | None = None,
        checkpoint_bytes: int | None = None,
        source_file: str = "",
    ) -> None:
        key = model.key
        source = source or OPEN_MODEL_ARCHITECTURE_SOURCES[key]
        prec = model.native_precision_key
        cache = models[key].native_precision_key
        models[key] = replace(model, native_precision_label=label, native_precision_note=note)
        profiles[key, prec] = QuantizationProfile(
            precision_key=prec,
            label=label,
            source_repo=source.repository.removeprefix("https://huggingface.co/"),
            source_revision=source.revision,
            source_downloads=0,
            captured_at=CAPTURED,
            source_kind="exact",
            quant_algo=label if prec == "fp8" else "Unquantized",
            # Preserve the catalog cache assumption independently of a
            # corrected storage precision. Explicit KV choices override it.
            kv_cache_format=cache.upper(),
            kv_cache_bytes_per_elem=1.0 if cache == "fp8" else 2.0,
            group_size=None,
            storage_format_counts=counts,
            compute_precision_shares=shares or {prec: 1.0},
            quantized=("FP8 projections and associated scales",) if prec == "fp8" else (),
            retained=("Higher-precision tensors included in the release inventory.",)
            if prec == "fp8"
            else ("Full published tensor inventory.",),
            total_weight_bytes_override=checkpoint_bytes,
            inactive_expert_bytes=inactive_bytes,
            active_weight_bytes_per_param_override=(
                active_bytes / (model.active_weight_params or model.active_params)
                if active_bytes
                else None
            ),
            notes=note,
            container="pytorch" if source_file else "safetensors",
            scheme=scheme,
            storage_evidence=storage,
            active_traffic_evidence="Estimated text-path reads. " + note,
            source_url=f"{source.repository}/blob/{source.revision}/{source_file}"
            if source_file
            else "",
        )

    for key, (bf16, fp32, optional_params, optional_bytes) in _BF16_MOE.items():
        counts = {"BF16": bf16}
        if fp32:
            counts["F32"] = fp32
        if key == "nem3no":
            counts["I64"] = 24
        payload = _storage_bytes(counts)
        # Router buffers and calibration scalars may be present in storage
        # without counting toward the published logical target total.
        logical = {
            "zaya1-8b": 8_840_488_784,
            "nemotron35-lightning": 31_577_937_344,
            "nem3s": 123_611_012_096 - 2_942_324_736,
        }.get(key, bf16 + fp32 - optional_params)
        model = replace(
            models[key],
            total_params=logical,
            native_runtime_weight_bytes=payload - optional_bytes if optional_bytes else 0,
        )
        note = (
            f"Full release {payload:,.0f} B. Assumes a target loader that omits {optional_bytes:,} B of optional next-token tensors. "
            if optional_bytes
            else "Full release resident, including any bundled auxiliary tensors. "
        )
        note += "Text reads use the active MoE estimate at BF16. Routing and small FP32 tensors are approximated."
        add(
            _with_optional_mtp(model, optional_params, optional_bytes),
            counts,
            note,
            active_bytes=model.active_params * 2,
        )

    for key, (total, inactive, rows) in _DENSE.items():
        model = _text_path(replace(models[key], total_params=total), total - inactive, rows)
        note = "Full BF16 release resident. "
        if inactive:
            note += f"Ordinary text reads omit {inactive:,} inactive modality or prediction parameters. "
        if rows:
            note += "One input row and the full output projection are read."
        elif not inactive:
            note += "Full-table traffic proxy where tying or loader behavior is unconfirmed."
        add(model, {"BF16": total}, note)

    for key, (fp8, bf16, scales, vision, tied) in _MISTRAL_FP8.items():
        total = fp8 + bf16 - scales
        model = replace(models[key], total_params=total, native_precision="fp8")
        # Small 4 packs all 128 experts together. Each has four BF16
        # calibration scalars, and one position selects four experts.
        inactive = _inactive_experts(model, model.layers) if model.is_moe else 0
        if model.is_moe:
            model = replace(
                model, active_params=total - inactive - vision - 131_072 * model.hidden_size
            )
        else:
            model = _text_path(model, total - vision, 0 if tied else 131_072)
        active_fp8 = fp8 - inactive
        share = active_fp8 / model.active_params
        active_bf16 = bf16 - vision - (0 if tied else 131_071 * model.hidden_size)
        if model.is_moe:
            active_bf16 -= model.layers * (model.moe_routed_experts - model.moe_active_experts) * 4
        add(
            model,
            {"BF16": bf16, "F8_E4M3": fp8},
            "Static FP8 projections with BF16 scales, embeddings, norms, output and any vision modules. "
            "Text reads exclude vision and charge one input row for untied embeddings. BF16 expansion is an estimate.",
            label="Static FP8 + BF16",
            storage="Pinned safetensors headers including static scales",
            scheme=QuantizationScheme(
                "E4M3", (), "BF16 per-tensor static activation and weight scales"
            ),
            shares={"fp8": share, "bf16": 1 - share},
            active_bytes=active_fp8 + 2 * active_bf16,
            inactive_bytes=inactive
            + 8 * model.layers * (model.moe_routed_experts - model.moe_active_experts)
            if model.is_moe
            else None,
        )

    for key, filename, revision, file_bytes, params in _RWKV:
        note = (
            f"Historical {filename}. ZIP metadata and tensor shapes give {params:,} BF16 elements. "
            "Assumes a contiguous BF16 load, one embedding lookup and a full output head. "
            "Reference FP32 matrix plus two 16-bit time shifts per block. Runtime repacking and state precision may vary."
        )
        OPEN_MODEL_ARCHITECTURE_SOURCES[key] = ModelArchitectureSource(
            "https://huggingface.co/BlinkDL/rwkv7-g1",
            revision,
            "Captured 2026-12-18. " + note,
            "README.md",
        )
        model = _text_path(
            replace(models[key], total_params=params, native_runtime_weight_bytes=2 * params),
            params,
            65_536,
        )
        add(
            model,
            {},
            note,
            label="BF16 PyTorch",
            storage="Historical .pth file bytes including archive overhead",
            checkpoint_bytes=file_bytes,
            source_file=filename,
            active_bytes=2 * model.active_weight_params,
        )

    # Croissant's published tensor file is FP32. The planner's BF16 slot
    # represents a serving cast, with file and load-time budgets kept apart.
    params = 1_345_431_552
    model = _text_path(
        replace(models["cr13"], total_params=params, native_runtime_weight_bytes=params * 2),
        params,
        32_002,
    )
    add(
        model,
        {"F32": params},
        "Published FP32 tensors. Assumes a BF16 serving cast and one input row per token. Loader workspace and kernel performance are unmeasured.",
        label="FP32 storage → BF16 serving estimate",
        scheme=QuantizationScheme("FP32 storage", (), "none"),
        active_bytes=model.active_weight_params * 2,
    )

    # Counts include optional tensors on disk. A loader that keeps those
    # tensors even with prediction disabled must reserve the full payload.
    # (E4M3, BF16, F32, F32 scales, optional logical params, optional bytes)
    for key, fp8, bf16, fp32, scales, optional, omitted in (
        (
            "glm53",
            751_226_191_872,
            2_103_729_152,
            45_872_560,
            45_853_104,
            9_952_920_576,
            10_032_632_960,
        ),
        (
            "mimo-v2.5",
            306_655_002_624,
            4_052_024_960,
            68_012_416,
            18_717_312,
            987_820_224,
            1_189_400_448,
        ),
        (
            "mimo-v2.5-pro",
            1_013_569_290_240,
            9_450_733_440,
            224_695_296,
            61_877_376,
            1_934_715_264,
            2_463_635_712,
        ),
    ):
        counts = {"BF16": bf16, "F8_E4M3": fp8, "F32": fp32}
        payload = _storage_bytes(counts)
        model = replace(
            models[key],
            total_params=fp8 + bf16 + fp32 - scales - optional,
            native_precision="fp8",
            native_runtime_weight_bytes=payload - omitted,
            bf16_weight_bytes_per_param=2.0,
            fp8_weight_bytes_per_param=1.0,
        )
        if key != "glm53":
            model = replace(
                model,
                moe_routed_experts=256 if key == "mimo-v2.5" else 384,
                moe_active_experts=8,
                moe_intermediate_dim=2048,
            )
        inactive = _inactive_experts(model, model.layers - (3 if key == "glm53" else 1))
        # MiMo 2.5 carries BF16 visual, audio_encoder and speech_embeddings
        # modules. Pro and GLM do not. All three have an untied input table.
        towers = 989_721_600 if key == "mimo-v2.5" else 0
        inputs = (154_880 if key == "glm53" else 152_576) * model.hidden_size
        model = replace(
            model,
            active_params=model.total_params - inactive - inputs - towers,
        )
        # The optional next-token layer is already outside the target.
        optional_fp8 = {
            "glm53": 9_875_619_840,
            "mimo-v2.5": 786_432_000,
            "mimo-v2.5-pro": 1_406_140_416,
        }[key]
        share = (fp8 - optional_fp8 - inactive) / model.active_params
        read = (
            payload
            - omitted
            - inactive * (1 + 4 / 128**2)
            - 2 * (towers + inputs - model.hidden_size)
        )
        add(
            _with_optional_mtp(model, optional, omitted),
            counts,
            f"Full release {payload:,.0f} B including block scales. Assumes a target loader that omits "
            f"{omitted:,} B of next-token tensors. Single-position reads skip inactive routed "
            "matrices and scales, non-text towers and all but one input row.",
            label="Block FP8 + BF16",
            storage="All pinned shard headers including next-token tensors",
            scheme=QuantizationScheme("E4M3", (128, 128), "FP32"),
            shares={"fp8": share, "bf16": 1 - share},
            active_bytes=read,
            inactive_bytes=inactive * (1 + 4 / 128**2),
        )

    # Hy4 Preview has a separate MXFP8 release. Scale tensors are physical
    # bytes, not additional parameters. The 130-shard release retains MTP.
    model = replace(models["hy4-preview"], total_params=779_930_197_312 + 30_795_421)
    inactive = _inactive_experts(model, 77)
    inputs = 120_832 * model.hidden_size
    mtp = 9_875_619_840 + 177_964_096
    model = replace(model, active_params=model.total_params - mtp - inactive - inputs)
    share = (770_289_303_552 - 9_875_619_840 - inactive) / model.active_params
    add(
        model,
        {
            "F8_E4M3": 770_289_303_552,
            "U8": 24_071_540_736,
            "BF16": 9_640_893_760,
            "F32": 30_795_421,
        },
        "Full preview release resident with 24.072 GB of MXFP8 scales. Ordinary reads exclude "
        "10,540,161,152 B of bundled MTP, inactive experts and scales, and all but one input row.",
        label="MXFP8 preview + BF16",
        storage="All 130 pinned safetensors headers",
        source=ModelArchitectureSource(
            "https://huggingface.co/tencent/Hy4-preview-FP8",
            "4215ec29de873a998e849cee902654490c7ff4d1",
        ),
        scheme=QuantizationScheme("E4M3", (32,), "E8M0"),
        shares={"fp8": share, "bf16": 1 - share},
        inactive_bytes=inactive * 33 / 32,
        active_bytes=813_765_813_492
        - 10_540_161_152
        - inactive * 33 / 32
        - 2 * (inputs - model.hidden_size),
    )

    model = replace(models["ml3"], total_params=670_564_352_000 + 5_467_752_960 - 40_928_000)
    inactive = _inactive_experts(model, 58)
    vision = 2_570_087_168
    inputs = 131_072 * model.hidden_size
    model = replace(model, active_params=model.total_params - vision - inputs - inactive)
    share = (670_564_352_000 - inactive) / model.active_params
    add(
        model,
        {"F8_E4M3": 670_564_352_000, "BF16": 5_467_752_960},
        "Published 272-shard FP8 release. Routed operators use block FP8 with BF16 scales. "
        "Text reads omit vision, inactive experts and their scales, and all but one input row. "
        "The 262,144-token served cap is below the positional ceiling.",
        label="FP8 + BF16",
        storage="All 272 pinned consolidated safetensors headers",
        scheme=QuantizationScheme("E4M3", (128, 128), "BF16"),
        shares={"fp8": share, "bf16": 1 - share},
        inactive_bytes=inactive * (1 + 2 / 128**2),
        active_bytes=681_499_857_920
        - inactive * (1 + 2 / 128**2)
        - 2 * (vision + inputs - model.hidden_size),
    )
    add(
        replace(models["qwen38-flash-next"], total_params=179_999_981_424),
        {"BF16": 179_999_981_424, "I64": 35},
        "Complete BF16 release including the N-gram table and bundled prediction layers. "
        "No host offload assumed. Text traffic uses the nominal 6B active estimate.",
        source=ModelArchitectureSource(
            "https://huggingface.co/Qwen/Qwen3.8-Flash-Next",
            "812d96e10a0dd82b69d749e68693698cf6c36daa",
        ),
        storage="All 131 pinned safetensors headers",
        active_bytes=12e9,
    )

    models["mm31"] = replace(
        models["mm31"],
        native_precision_label="BF16 proxy",
        native_precision_note="No published checkpoint. Size, storage and local execution are hypothetical.",
    )
    return profiles
