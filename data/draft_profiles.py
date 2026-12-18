"""Draft profiles checked 2026-12-18. Checkpoint bytes and traffic are distinct."""

from dataclasses import replace

from .checkpoints import DEEPSEEK_FLASH_DSPARK_BYTES
from .model_class import DraftTensorGroups, SpeculativeProfile, _dspark_profile


def liquid_dspark(
    repo: str, revision: str, params: int, vocab: int, alpha: float, note: str
) -> SpeculativeProfile:
    # Each layer projects K and V from the same five-layer target fusion.
    # https://github.com/sgl-project/sglang/blob/bb7ed1eb4529976451dab4af73ad5d12638c8456/python/sglang/srt/models/dspark.py#L741-L810
    width = 2048
    prefill = 5 * width * width + 5 * 2 * width * 8 * 64
    return replace(
        _dspark_profile(
            params,
            alpha,
            f"https://huggingface.co/LiquidAI/{repo}-DSpark/blob/{revision}/config.json",
            note + " Five full-attention layers with BF16 KV. Prompt work estimates target "
            "fusion and KV projections. Shared logits and Markov lookup are traffic proxies. "
            "Acceptance source https://www.liquid.ai/blog/lfm2.5-dspark",
            exact_weight_bytes=2 * params,
            default_k=9,
        ),
        acceptance_measured=True,
        evidence_url="https://www.liquid.ai/blog/lfm2.5-dspark",
        draft_compute_precision="bf16",
        draft_query_heads=32,
        draft_kv_heads=8,
        draft_head_dim=64,
        draft_tensors=DraftTensorGroups(
            shared_head_params=width * vocab,
            lookup_params=256 * vocab,
            lookup_width=256,
            prefill_params=prefill,
            prefill_bytes=2 * prefill,
        ),
    )


# The original and NVIDIA NVFP4 variants have identical mtp.* headers in shards
# 46–48. The 4,705 tensors are already present in both checkpoint totals.
# https://huggingface.co/nvidia/DeepSeek-V4-Flash-0731-NVFP4/tree/f1caa71142bd0be02f728c79f75042ac1e461579
# inference/config.json and inference/model.py define three uncompressed
# 128-token windows. Each row is one 512-wide latent, including RoPE.
DEEPSEEK_FLASH_DSPARK = replace(
    _dspark_profile(
        19_845_850_983,
        0.773565,
        "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/tree/7872f01b1d1fe23eabc4c98b48bffcef5a386062",
        "The 0731 release includes three DSpark stages. The serving guide uses k=7 "
        "for vLLM while the reference script uses a five-position block. The planner uses "
        "the serving recipe with an unmeasured Kimi acceptance prior. BF16 window storage "
        "and compute are conservative proxies. Prefill projects target features and KV only.",
        exact_weight_bytes=DEEPSEEK_FLASH_DSPARK_BYTES,
        draft_layers=3,
    ),
    weights_in_target=True,
    draft_query_heads=64,
    draft_kv_heads=1,
    draft_joint_kv=True,
    draft_head_dim=512,
    draft_window=128,
    draft_compute_precision="bf16",
    draft_tensors=DraftTensorGroups(
        shared_head_params=129_280 * 4096,
        lookup_params=129_280 * 256,
        lookup_width=256,
        routed_params=3 * 256 * 3 * 4096 * 2048,
        routed_bytes=10_267_656_192,
        # main_proj, main_norm and three wkv/kv_norm groups.
        prefill_params=56_628_736,
        prefill_bytes=56_637_824,
    ),
)


# Config and tensor header. The attention and embedding tables are BF16.
# ModelOpt NVFP4 also packs the fusion, feed-forward and Markov output matrices.
NEMOTRON_LIGHTNING_DSPARK = replace(
    _dspark_profile(
        967_580_096,
        0.7644254016,
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark/tree/6d127b50ecd98562cea85d0087680b7d86091fb0",
        "SPEED-Bench mean acceptance length 3.75. Six 1024-token sliding windows, "
        "BF16 KV and W4A16 compute proxy. Prompt work estimates the fusion and KV projections. "
        "The shared output projection and acceptance need runtime calibration.",
        exact_weight_bytes=1_349_045_200,
        draft_layers=6,
    ),
    acceptance_measured=True,
    draft_compute_precision="bf16",
    draft_query_heads=32,
    draft_kv_heads=2,
    draft_head_dim=128,
    draft_window=1024,
    draft_tensors=DraftTensorGroups(
        shared_head_params=131_072 * 2688,
        lookup_params=131_072 * (2688 + 512),
        lookup_width=2688 + 512,
        prefill_params=51_613_056,
        prefill_bytes=40_907_524,
    ),
)


def fitted_alpha(k: int, tau: float) -> float:
    """Invert the planner's geometric prefix model at a published cycle length."""
    if not 1 < tau < k + 1:
        raise ValueError(f"Invalid mean emitted length {tau} at k={k}")
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = (lo + hi) / 2
        if sum(mid**j for j in range(k + 1)) < tau:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fit_lengths(profile: SpeculativeProfile, lengths: dict[int, float]) -> SpeculativeProfile:
    """Preserve any legacy manual depths without claiming a measurement at those depths."""
    alphas = tuple((k, fitted_alpha(k, tau)) for k, tau in sorted(lengths.items()))
    return replace(
        profile,
        supported_ks=tuple(sorted(set(profile.supported_ks) | lengths.keys())),
        acceptance_alpha_by_k=alphas,
        acceptance_alpha=dict(alphas).get(profile.default_k, profile.acceptance_alpha),
        acceptance_measured=True,
    )


def companion(
    method: str,
    repo: str,
    revision: str,
    downloads: int | None,
    params: int,
    *,
    k: int,
    shape: tuple[int, int, int, int],
    context: int,
    note: str,
    evidence: str = "",
    tau: float | dict[int, float] | None = None,
    window: int = 0,
    full_layers: int = 0,
    payload: int = 0,
    shared_head: int = 0,
    label: str = "",
    prior: float = 0.60,
    path: str = "",
    shared_kv: bool = False,
    depths: tuple[int, ...] = (),
    joint: bool = False,
    bundled: bool = False,
    embedding: int = 0,
    output: int = 0,
    active: int = 0,
    prefill: int = 0,
    lookup: tuple[int, int] = (0, 0),
    survival: tuple[float, ...] = (),
) -> SpeculativeProfile:
    """A pinned draft module. Shape is layers, Q heads, KV heads, head width.

    Only explicitly reported depths get a fit. The fallback is a sensitivity
    assumption for documented recipes without acceptance traces. Never back
    solve acceptance from a speedup or the repository's download count.
    """
    layers, queries, heads, width = shape
    parallel = method in ("dfly2", "dflash", "dflash2", "dspark", "dspark-stable", "lilicorr")
    algorithm = {
        "eagle3": "EAGLE-3",
        "eagle": "EAGLE",
        "dflash": "DFlash",
        "dflash2": "DFlash 2",
        "dspark": "DSpark",
        "mtp": "MTP",
        "dfly2": "DFly2",
        "lilicorr": "LiLiCorr",
        "eagle3-nvidia": "EAGLE-3 short",
        "eagle3-v3": "EAGLE-3 v3",
        "mtp-v2": "MTP v2",
        "dspark-stable": "DSpark GQA",
    }[method]
    profile = SpeculativeProfile(
        label=label or f"{algorithm} · {repo.split('/')[0]}",
        method=method,
        draft_params=params,
        draft_layers=layers,
        parallel_draft=parallel,
        default_k=k,
        acceptance_alpha=prior,
        kv_overhead=0,
        source=f"https://huggingface.co/{repo}/tree/{revision}{path}",
        note=note,
        downloads_30d=downloads,
        evidence_url=evidence,
        exact_weight_bytes=payload or 2 * params,
        active_params=active or params - embedding,
        draft_embedding_params=embedding,
        draft_output_params=output,
        draft_joint_kv=joint,
        weights_in_target=bundled,
        prefix_survival_by_k=((k, survival),) if survival else (),
        supported_ks=depths or (k,),
        verify_anchor_positions=1 if parallel else 0,
        draft_compute_precision="bf16",
        draft_query_heads=queries,
        draft_kv_heads=heads,
        draft_head_dim=width,
        draft_window=window,
        draft_full_layers=full_layers,
        draft_max_context=context,
        shares_target_kv=shared_kv,
        shared_output_params=0 if prefill else shared_head,
        draft_tensors=DraftTensorGroups(shared_head, lookup[0], lookup[1], prefill, 2 * prefill)
        if prefill
        else None,
    )
    if tau is None:
        return profile
    return fit_lengths(profile, tau if isinstance(tau, dict) else {k: tau})
