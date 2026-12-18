"""Combine exact-target draft choices after checkpoint and modality derivation."""

from dataclasses import replace

from .draft_companions import COMPANIONS
from .draft_profiles import companion, fit_lengths
from .model_class import DraftTensorGroups, Model, SpeculativeProfile
from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES

DRAFT_REVIEW_DATE = "2026-12-18"

_FLASH_1214_SWEEP = "https://gpustack.ai/blog/deepseek-v4-1-flash-1214-a100/"
ACCEPTANCE_NOTES = {
    _FLASH_1214_SWEEP: (
        "Flash 1214 uses DSpark acceptance measured on 8× A100 at 1–64 users. "
        "Speeds and user limits are estimates."
    ),
}

# Companion repositories only. A download of a target that includes MTP
# cannot establish that the user loaded or ran the optional module.
_EXISTING_DOWNLOADS = {
    ("lfm2.5-1.2b-instruct", "dspark"): 2_383,
    ("lfm2.5-2.6b", "dspark"): 844,
    ("lfm2.5-8b-a1b", "dspark"): 938,
    ("qwen38-27b", "dspine"): 9_336,
    ("qwen38-27b", "qwen35-4b"): 5_449,
    ("qwen38-27b", "qwen35-08b"): 3_161,
    ("qwen38-27b", "llama32-1b"): 3_387,
    ("amazon-ergo", "dspark"): 8_739,
    ("kimi-k3.1-pro", "dspark"): 3_194,
    ("nemotron35-lightning", "dspark"): 7_792,
}

_QWEN35_MTP = {
    "q4": {3: 3.266, 7: 4.626, 15: 5.610},
    "q9": {3: 3.229, 7: 4.551, 15: 5.438},
    "q35": {3: 3.209, 7: 4.494, 15: 5.238},
}


def _comparison_source(key: str, method: str = "dflash2") -> str:
    return next(p.source for p in COMPANIONS[key] if p.method == method)


def _qwen_mtp(
    repo: str,
    revision: str,
    params: int,
    routed: int,
    active: int,
    heads: int,
    kv: int,
    width: int,
    fp8: int,
    routed_fp8: int,
    k: int,
    tau: dict[int, float] | None,
    evidence: str,
    note: str,
    *,
    bundled: bool = True,
    sparse: bool = False,
    packed_experts: bool = False,
) -> SpeculativeProfile:
    # Indexed MTP tensors share the target output projection. NVFP4 targets
    # retain BF16 MTP except Flash-Next, which keeps FP8 expert matrices.
    profile = companion(
        "mtp",
        repo,
        revision,
        None,
        params,
        k=k,
        shape=(1, heads, kv, 256),
        context=0,
        bundled=bundled,
        active=params - routed + active,
        shared_head=width * 248_320,
        label="Native MTP",
        tau=tau,
        evidence=evidence,
        note=note,
    )
    return replace(
        profile,
        exact_weight_bytes_by_precision=(
            ("fp8", fp8),
            ("nvfp4", fp8 if packed_experts else 2 * params),
        ),
        routed_bytes_by_precision=(
            ("fp8", routed_fp8),
            ("nvfp4", routed_fp8 if packed_experts else 2 * routed),
            ("bf16", 2 * routed),
        ),
        draft_sparse_top_k=2048 if sparse else 0,
        draft_index_bytes_per_token=64 if sparse else 0,
    )


def _deepseek(key: str) -> SpeculativeProfile:
    # Native Flash 1017 and 1214 share the 3-of-128 topology and 2,401 mtp.*
    # tensors. Resolve each release's own pin after catalog assembly.
    source = OPEN_MODEL_ARCHITECTURE_SOURCES[key]
    pro = key == "deepseek-v4-pro"
    w, rank = (7168, 512) if pro else (5120, 256)
    stage = 3 * w * w + 3 * 512 * w
    profile = replace(
        companion(
            "dspark",
            source.repository.removeprefix("https://huggingface.co/"),
            source.revision,
            None,
            77_498_408_103 if pro else 14_225_362_530,
            k=7 if pro else 5,
            shape=(3, 128 if pro else 64, 1, 512),
            context=1_048_576,
            window=128,
            joint=True,
            payload=41_979_375_900 if pro else 7_932_874_632,
            bundled=True,
            note="Bundled DSpark. The vLLM recipe supplies the depth. Acceptance is an unmeasured prior. BF16 window and compute proxies. Validate generated text against Off on the exact runtime.",
            evidence="https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro"
            if pro
            else "https://github.com/vllm-project/vllm/blob/main/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml",
        ),
        draft_expert_share=6 / 384 if pro else 3 / 128,
        draft_tensors=DraftTensorGroups(
            shared_head_params=129_280 * w,
            lookup_params=129_280 * rank,
            lookup_width=rank,
            routed_params=76_101_451_776 if pro else 13_589_544_960,
            routed_bytes=40_428_896_256 if pro else 7_219_445_760,
            prefill_params=stage + w + 3 * 512,
            prefill_bytes=stage + stage // (128**2 if pro else 32**2) + 2 * (w + 3 * 512),
        ),
    )
    if key != "deepseek-v4.1-flash-1214":
        return profile

    # GPUStack §5, checked 2026-12-18. Each row is P(accepted prefix >= j)
    # in a separate fixed-depth run. Do not mix in the H100 PCIe light-load
    # snapshot, or treat the aggregate fraction of proposals accepted as alpha.
    survival = (
        (3, (0.681, 0.387, 0.215)),
        (4, (0.6913, 0.4025, 0.2387, 0.1240)),
        (5, (0.699, 0.409, 0.239, 0.135, 0.054)),
    )
    # Geometric equivalents are for the existing alpha readout. The decoder
    # consumes the individual survival probabilities unless the user overrides.
    fitted = fit_lengths(profile, {k: 1 + sum(row) for k, row in survival})
    return replace(
        fitted,
        prefix_survival_by_k=survival,
        evidence_url=_FLASH_1214_SWEEP,
        note=(
            "Bundled DSpark. GPUStack measured prefix acceptance at k=3, 4 and 5 on "
            "8× A100 SXM4, vLLM 0.35.0, fixed verification, one prompt, temperature 0 "
            "and 256 output tokens. The fastest tested setting was k=4 for one user "
            "and k=3 for 64 users, the highest load tested. No matched Off baseline "
            "was published. α is the equivalent constant acceptance. "
            "Speed and the best depth are estimates. Check runtime support, output "
            "quality and acceptance on your workload. BF16 window and compute proxies."
        ),
    )


def _dfly(flash: bool) -> SpeculativeProfile:
    bf16, fp8 = (1_691_372_866, 973_185_986) if flash else (6_582_933_122, 3_367_867_202)
    return replace(
        companion(
            "dfly2",
            "tencent/Hy4-flash" if flash else "tencent/Hy4",
            "eccd3123eec73f2040f4c9ed0de1883593470510"
            if flash
            else "c10c0de5b6f850703fb0a90e65d1c32b558b9167",
            None,
            bf16 // 2,
            k=5,
            shape=(5, 32 if flash else 64, 1, 576),
            joint=True,
            shared_kv=True,
            shared_head=120_832 * (3072 if flash else 6144),
            context=1_048_576,
            window=2048,
            label="DFly2 · shared KV",
            evidence="https://github.com/Tencent/AngelSpec",
            note="Optional five-layer module. vLLM dfly, block 6. Reuses the target's sparse indices and KV. Reads capped at 2,048 positions per layer. Acceptance is a prior for the bundled release.",
        ),
        exact_weight_bytes_by_precision=(("fp8", fp8),),
    )


def _ling(release: str, revision: str, tau: float | None, workload: str) -> SpeculativeProfile:
    air = release == "Ling-3.2-air"
    params, payload = (3_072_194_048, 3_087_373_440) if air else (8_174_197_248, 8_211_859_968)
    routed = 3_019_898_880 if air else 8_053_063_680
    return replace(
        companion(
            "mtp",
            f"inclusionAI/{release}",
            revision,
            None,
            params,
            k=3,
            tau=tau,
            evidence=f"https://docs.sglang.io/cookbook/autoregressive/InclusionAI/{release}",
            shape=(1, 32 if air else 64, 1, 576),
            joint=True,
            payload=payload,
            context=262_144,
            active=params - routed * 504 // 512,
            shared_head=157_184 * (2560 if air else 4096),
            label="Native MTP",
            note=f"Optional FP8 next-token layer. {workload} BF16 compute and full MLA history are conservative estimates.",
        ),
        verify_anchor_positions=1,
        routed_bytes_by_precision=(("fp8", routed + routed // 4096),),
    )


def _mimo(flash: bool) -> SpeculativeProfile:
    return replace(
        companion(
            "mtp",
            "XiaomiMiMo/MiMo-V2.6-Flash-RL" if flash else "XiaomiMiMo/MiMo-V2.6-Pro-RL",
            "dcd3fd83fb181622fbc606fbb1709901982a62c2"
            if flash
            else "b61f21852680ee02a29e946e18cf8697f4844061",
            None,
            987_820_224 if flash else 1_934_715_264,
            k=3,
            shape=(3, 64 if flash else 128, 8, 192),
            payload=1_189_400_448 if flash else 2_463_635_712,
            context=1_048_576,
            window=128,
            shared_head=152_576 * (4096 if flash else 6144),
            bundled=True,
            label="Native MTP · three stages",
            tau=2.50 if flash else None,
            evidence="https://github.com/vllm-project/recipes/issues/1046"
            if flash
            else "https://recipes.vllm.ai/XiaomiMiMo/MiMo-V2.6-Pro-RL",
            note="Three sequential prediction modules, one per step. Packaged with MXFP4. The 192-wide key bounds the 128-wide value. "
            + ("Community MI210 single-stream prose fit." if flash else "Acceptance is a prior."),
        ),
        sequential_stages=3,
        bundled_precisions=("mxfp4",),
    )


_PROSE = "https://gurubase.io/blog/2026/qwen4-35b-a3b-vs-qwen3-8-27b-h200-vllm-sglang-benchmark/"
_NATIVE = {
    "hy4": _dfly(False),
    "hy4-flash": _dfly(True),
    "ling32-air": _ling(
        "Ling-3.2-air",
        "ff099487f6f57165e6fa9386ad61fddfafc78b76",
        2.48,
        "SGLang NEXTN, GB300 TP4. ShareGPT fit at three steps. GSM8K reached 2.86.",
    ),
    "ling32-flash": _ling(
        "Ling-3.2-flash",
        "e3042e5f03c61d012b1574a0956bb03b16f464fc",
        2.47,
        "SGLang NEXTN, H200 TP8 and GB300 TP4. Low end of ShareGPT range 2.47–2.56 at three steps. Disable DCP.",
    ),
    "ling31-flash-560b-a25b": _ling(
        "Ling-3.1-flash",
        "276cca72bbd8b95693032848bfd638460b529b8b",
        None,
        "Three-step vLLM recipe. SGLang reports 2.13 on 30 text prompts without specifying the depth. Use a prior.",
    ),
    "mimo-v2.6-pro-rl": _mimo(False),
    "mimo-v2.6-flash-rl": _mimo(True),
    "hy4-preview": companion(
        "mtp",
        "tencent/Hy4-preview",
        "705d81ee51566a186d645b74c974d642ef2828fe",
        None,
        10_053_583_936,
        k=3,
        shape=(1, 64, 1, 576),
        context=1_048_576,
        joint=True,
        active=700_000_000,
        shared_head=6144 * 120_832,
        payload=10_540_161_152,
        bundled=True,
        label="Native MTP · preview",
        note="Published vLLM and SGLang recipes. The card reports 0.7B active. Full MLA history and acceptance are planning proxies.",
    ),
    "glm53": companion(
        "mtp",
        "zai-org/GLM-5.3",
        "187fb9fff6319062325ff825627ef6db084d9bc6",
        None,
        9_952_920_576,
        k=7,
        shape=(1, 64, 1, 576),
        context=1_048_576,
        joint=True,
        active=9_952_920_576 - 248 * 3 * 6144 * 2048,
        shared_head=6144 * 154_880,
        payload=10_032_632_960,
        tau=3.81,
        label="Native MTP",
        evidence=_comparison_source("glm53"),
        note="Inco SGLang MT-Bench at T=1. The FP8 target excludes this next-token module. Full MLA history is a conservative proxy.",
    ),
    "qwen38-27b": _qwen_mtp(
        "Qwen/Qwen3.8-27B",
        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        424_699_392,
        0,
        0,
        24,
        4,
        5120,
        477_199_744,
        0,
        7,
        {3: 2.66, 7: 3.74},
        _PROSE,
        "One bundled layer. The k=3 fit uses H200 prose. The k=7 fit uses Inco's SGLang MT-Bench run on H200 at T=1. These workloads differ.",
    ),
    "qwen38-flash-next": _qwen_mtp(
        "Qwen/Qwen3.8-Flash-Next-FP8",
        "236dfdf285828023ca3bcd3f37366c58a3469b13",
        2_607_150_848,
        2_516_582_400,
        49_152_000,
        24,
        2,
        2560,
        2_698_026_496,
        2_516_889_600,
        3,
        {3: 2.50},
        _comparison_source("qwen38-flash-next"),
        "Bundled layer. SGLang QSA, FP8 target, TP1, MT-Bench at T=1. FP8 traffic uses the equivalent packed expert layout.",
        sparse=True,
        packed_experts=True,
    ),
    "qwen38-2.4t-a95b": _qwen_mtp(
        "Qwen/Qwen3.8-2.4T-A95B",
        "207bd685a7e3696cfaff12ded7c6a7ea0f88c996",
        26_378_027_520,
        25_769_803_776,
        503_316_480,
        64,
        4,
        8192,
        26_989_396_992,
        25_772_949_504,
        3,
        None,
        "https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen3.8-2.4T-A95B.yaml",
        "Bundled layer. Three-step recipe. No matched three-step acceptance trace. Check pipeline support.",
    ),
    "qwen4-35b-a3b": _qwen_mtp(
        "Qwen/Qwen4-35B-A3B",
        "849378c8db0d4537b7c6731738147378729d8920",
        858_624_768,
        805_306_368,
        25_165_824,
        16,
        2,
        2048,
        912_139_776,
        805_502_976,
        3,
        {3: 2.15},
        _PROSE,
        "Optional QSA module excluded from the target. H200 prose fit. Use the head matching the pinned release. Sparse attention compute uses a full-query upper bound.",
        bundled=False,
        sparse=True,
    ),
    "inkling-2-mini": companion(
        "dspark",
        "thinkingmachines/Inkling-2-Mini",
        "b85c3cfa615fc413cc9af3379f491b963f3b586a",
        None,
        317_897_872,
        k=7,
        shape=(3, 24, 8, 128),
        window=1024,
        full_layers=1,
        context=1_048_576,
        tau=2.95,
        shared_head=201_024 * 2304,
        evidence=_comparison_source("inkling-2-mini"),
        note="Separate mtp.safetensors outside the target index. Inco SGLang comparison on MT-Bench at T=1.",
    ),
    "inkling-2-small": companion(
        "dspark",
        "thinkingmachines/Inkling-2-Small",
        "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
        None,
        1_711_710_384,
        k=7,
        shape=(5, 48, 8, 128),
        window=1024,
        full_layers=1,
        context=1_048_576,
        tau=4.5,
        shared_head=201_024 * 4608,
        evidence="https://recipes.vllm.ai/thinkingmachines/Inkling-2-Small",
        note="Separate mtp.safetensors outside the target index. vLLM GSM8K acceptance is workload dependent.",
    ),
    "minimax-m3.1-flash": companion(
        "dspark",
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "262ae6830934f3512211081b8a3f16425b93a239",
        None,
        1_958_493_697,
        k=7,
        shape=(5, 64, 4, 128),
        window=4096,
        context=1_048_576,
        tau=3.08,
        payload=2_301_852_674,
        evidence=_comparison_source("minimax-m3.1-flash"),
        path="/dspark",
        note="Separate mixed-precision draft. Inco SGLang comparison on MT-Bench at T=1. Compute and KV use BF16 proxies.",
    ),
}


def reviewed_profiles(model: Model) -> tuple[SpeculativeProfile, ...]:
    key = model.key
    result: list[SpeculativeProfile] = []
    for p in model.speculative_profiles:
        if (key, p.method) in _EXISTING_DOWNLOADS:
            p = replace(p, downloads_30d=_EXISTING_DOWNLOADS[key, p.method])
        if key == "amazon-ergo" and p.method == "dspark":
            p = fit_lengths(
                replace(p, evidence_url="https://recipes.vllm.ai/Amazon-FMR/Ergo"), {8: 4.31}
            )
        if key == "glm53f" and p.method == "mtp":
            p = replace(
                p,
                source=OPEN_MODEL_ARCHITECTURE_SOURCES[key].config_url,
                evidence_url="https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx",
            )
        if key in {"q08", "q2", "q4", "q9", "q35"} and p.method == "mtp":
            p = replace(
                p,
                source=OPEN_MODEL_ARCHITECTURE_SOURCES[key].config_url,
                draft_compute_precision="bf16",
                shared_output_params=model.hidden_size * 248_320,
                draft_query_heads=model.num_heads,
                draft_kv_heads=model.kv_heads,
                draft_head_dim=256,
                kv_overhead=0,
            )
            if key in _QWEN35_MTP:
                p = fit_lengths(
                    replace(
                        p,
                        evidence_url=_comparison_source(key, "dflash"),
                        note="Native one-layer head. SGLang B200 greedy MT-Bench at concurrency 1. The published fits cover k=3, 7 and 15. Other depths retain the original prior.",
                    ),
                    _QWEN35_MTP[key],
                )
        result.append(p)
    if key in {"deepseek-v4-pro", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"}:
        result.append(_deepseek(key))
    if key in _NATIVE:
        result.append(_NATIVE[key])
    result.extend(COMPANIONS.get(key, ()))
    return tuple(result)


def draft_exclusion(key: str) -> str:
    """What evidence is missing for a target without a selectable profile."""
    if key.startswith("apertus15-"):
        return "No assistant with a confirmed Apertus 1.5 target, footprint and serving configuration was found."
    if key == "dory1-4b-2loop":
        return "Other Nemotron draft heads lack validation with Dory’s two-loop execution."
    if key == "cr13":
        return "No CroissantLLMChat v0.1 companion with a supported serving recipe was found."
    if key == "mx87":
        return "The published EAGLE tree result does not establish a fixed-depth verification cost for this Mixtral release."
    if key == "hy-memory-30b-a3b":
        return "No draft was validated against this memory model's specialized inference path."
    if key.startswith("rwkv"):
        return "Recurrent state rollback and a matching RWKV7 draft have not been established."
    if key.startswith("ternary-bonsai"):
        return "No validated draft for this exact GGUF pack and PrismML runtime."
    if key.startswith("lfm3-"):
        return "The instruct drafter has no matching validation for this LFM3 variant."
    if key.startswith("lfm"):
        return "The released LiquidAI DSpark pairings cover other sizes or instruction variants."
    if key.startswith("granite"):
        return "No matched assistant with a serving recipe for this exact Granite chat release."
    if key.startswith("tiny-aya") or key.startswith("command-"):
        return "Cohere's North Mini Code companions target a different checkpoint."
    if key.startswith("inkling"):
        return "The available recipes require a specific NVFP4 target. This planner cannot validate the pairing for all its artifacts."
    if key.startswith("zaya") or key == "mm31":
        return "Insufficient public checkpoint evidence for an exact local draft pairing."
    if key == "mimo-v2.6-distill-qwen-9b":
        return "The configuration mentions MTP, but the released index lacks the draft tensors."
    if key in {"cs22", "ms32", "n3", "n8", "n14", "dv24", "dv123"}:
        return "Other Mistral releases have assistants. The exact version, runtime or draft footprint remains unresolved here."
    if key in {"laguna-m1", "kimi-linear-48b", "nem3no", "nemotron35-bolt-e2b"}:
        return "Published family drafters are not interchangeable with this checkpoint."
    return "No exact-target drafter with enough public evidence to estimate memory and verification work."
