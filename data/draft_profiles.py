"""DSpark profiles checked 2026-12-18. Checkpoint bytes and traffic are distinct."""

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
