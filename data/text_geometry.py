"""Text cache layouts from the 2026-12-18 audit of da53114.

Schedules follow the pinned config.json files in OPEN_MODEL_ARCHITECTURE_SOURCES
(layer_types, hybrid_layer_pattern, indexer_types, hybrid_override_pattern or
layers_block_type). The original MiMo and LFM pins missing there are noted below.
Runtime storage assumptions use vLLM 5d3e67d5f2f52808c5f42c7b0c4b22bd0c1ad5be.
These are logical buffers. Allocator pages, padding and kernel workspaces vary.
"""

from dataclasses import replace

from .model_class import Model

# One symbol per decoder layer in execution order. F = full, W = windowed,
# I = sparse attention with its own index, S = sparse with reused selections,
# R = linear attention, C = standalone short convolution, M = Mamba, E = FFN.
_LFM2_SMALL = "CCFCCFCCFCFCFCFC"
_LFM2_MEDIUM = "CCFCCFCCCFCCCFCCCFCCCFCCFCCFCC"
_LFM2_LARGE = "CCFC" * 10
_LFM3 = "CCFC" + "WCFC" * 5
_MIMO = "FWWWWF" + "WWWWWF" * 7
_MIMO_PRO = "FWWWWWWF" + "WWWWWWWF" * 6 + "WWWWWWF" * 2
_HY4 = "II" + "SSSI" * 19
_NEMOTRON_SUPER = (
    "MEMEMEMFEMEMEMEMFEMEMEMEMFEMEMEMEMEMFEMEMEMEMEMFEMEMEMEMEMFEMEMEMEMEMFEMEMEMEMFEMEMEMEME"
)
_NEMOTRON_NANO = "MEMEMFEMEMEMFEMEMEMFEMEMEMFEMEMEMFEMEMEMEMFEMEMEMEME"

LAYER_PATTERNS = {
    "ge2": "WWWWF" * 7,
    "ge4": "WWWWWF" * 7,
    "g12": "WWWWWF" * 8,
    "g26": "WWWWWF" * 5,
    "g31": "WWWWWF" * 10,
    "nemotron35-bolt-e2b": "WWWWF" * 7,
    # LFM2-700M full_attn_idxs = 2, 5, 8, 10, 12, 14 (zero based).
    "lfm2-700m": _LFM2_SMALL,
    "lfm2.5-350m": _LFM2_SMALL,
    "lfm2.5-1.2b-instruct": _LFM2_SMALL,
    "lfm2.5-1.2b-thinking": _LFM2_SMALL,
    "lfm2.5-2.6b": _LFM2_MEDIUM,
    "lfm2.5-vl-3b": _LFM2_MEDIUM,
    "lfm2.5-8b-a1b": "CCFCCCFCCCFCCCFCCCFCCFCC",
    "lfm2-24b-a2b": _LFM2_LARGE,
    "lfm2.5-24b-a2b": _LFM2_LARGE,
    "lfm3-1.7b": _LFM3,
    "lfm3-1.7b-base": _LFM3,
    "lfm3-vl-2b": _LFM3,
    "lfm3-omni-2b": _LFM3,
    "lfm3-audio-2b": _LFM3,  # Same text backbone, as in models_lfm3.
    "q08": "RRRF" * 6,
    "q2": "RRRF" * 6,
    "q4": "RRRF" * 8,
    "q9": "RRRF" * 8,
    "q35": "RRRF" * 10,
    "qwen38-27b": "RRRF" * 16,
    "qwen38-2.4t-a95b": "RRRF" * 23,
    "qwen38-flash-next": "RRRI" * 12,
    "qwen4-35b-a3b": "RRRI" * 10,
    "amazon-ergo": "WWWF" * 16,
    "muse-glimmer-30b": "WWWF" * 13,
    "hy4": _HY4,
    "hy4-preview": _HY4,
    "hy4-flash": "II" + "WWWI" * 10,
    "glm53": "II" + "ISSS" * 19,
    "glm53f": "RRRI" * 11 + "R",
    "kimi-k3": "RRRF" * 23 + "F",
    "kimi-k3.1-pro": "RRRI" * 23 + "I",
    "kimi-linear-48b": "RRRF" * 6 + "RRF",
    "minimax3": "FFF" + "I" * 57,
    "minimax-m3.1-flash": "I" * 60,
    "nem3s": _NEMOTRON_SUPER,
    "nemotron35-super-vl": _NEMOTRON_SUPER,
    "nem3no": _NEMOTRON_NANO,
    "nemotron35-lightning": _NEMOTRON_NANO,
    # Packed Bolt lacks a full config. Keep its explicit Super backbone proxy.
    "nemotron35-bolt-74b": _NEMOTRON_SUPER,
    "laguna-xs-2-1": "FWWW" * 10,
    "laguna-s-2-1": "FWWW" * 12,
    "beam-1.0-501b-a23b": "WWWWWF" * 8 + "WWWF",
    "mimo-v2.5": _MIMO,
    "mimo-v2.5-pro": _MIMO_PRO,
    "mimo-v2.6-flash-rl": _MIMO,
    "mimo-v2.6-pro-rl": _MIMO_PRO,
    "mimo-v2.6-distill-qwen-9b": "RRRF" * 8,
    "mellum2.1-12b-a2.5b-thinking": "WWWF" * 7,
    "gpt-oss-20b": "WF" * 12,
    "gpt-oss-120b": "WF" * 18,
    "command-a-plus-05-2026": "WWWF" * 8,
    "north-mini-code-1-0": "FWWW" * 12 + "F",
    "kolibri-1-78b-a3.46b": "WWWWF" * 10,
    "recursive-flint-40b-a2.5b": "F" + "FWWW" * 11 + "FWWF",
    "dory1-4b-2loop": "WWWF" * 14,
    "inkling": "WWWWWF" * 11,
    "inkling-small-preview": "WWWWWF" * 7,
    "inkling-2-small": "WWWWWF" * 8,
    "inkling-2-mini": "WWWWWF" * 8,  # Core layers 6:18 execute three times.
    # Grouped KDA/MLA layouts use one final MLA block per layer_group_size.
    "ling32-air": "RRRRRF" * 7,
    "ling32-flash": "RRRRRRRF" * 9,
    "ling31-flash-560b-a25b": "RRRRRRRF" * 9,
    # Packed and gated releases: assume the corresponding base-family order.
    "ternary-bonsai-2-2b": "RRRF" * 6,
    "ternary-bonsai-2-4b": "RRRF" * 8,
    "ternary-bonsai-2-9b": "RRRF" * 8,
    "ternary-bonsai-2-27b": "RRRF" * 16,
    "ternary-bonsai-2.5-27b": "RRRF" * 16,
    "tiny-aya-global": "WWWF" * 8,
    "tiny-aya-earth": "WWWF" * 8,
    "tiny-aya-fire": "WWWF" * 8,
    "tiny-aya-water": "WWWF" * 8,
    "nemotron35-bolt-e4b": "WWWWWF" * 7,
}

MAMBA_MODELS = frozenset(key for key, pattern in LAYER_PATTERNS.items() if "M" in pattern)

# ASR decoder backbones share these stage schedules. Keep each release's
# own attention dimensions and recurrent precision from the speech catalog.
LAYER_PATTERNS.update(
    {
        "gemma-4-e2b-asr": LAYER_PATTERNS["ge2"],
        "gemma-4-e4b-asr": LAYER_PATTERNS["ge4"],
        "gemma-4-12b-unified-asr": LAYER_PATTERNS["g12"],
        "sov-transcribe-1": LAYER_PATTERNS["g26"],
        "inkling-asr": LAYER_PATTERNS["inkling"],
        "inkling-small-asr": LAYER_PATTERNS["inkling-small-preview"],
        "nvidia-nemotron-3.5-transcribe-30b-a4b": _NEMOTRON_NANO,
    }
)

# vLLM models/glm5next/common/attention.py:132-185 stores raw BF16 K and gate.
# models/qwen4_exp/{common,nvidia}/qsa_indexer.py stores one raw BF16 K plus
# three int64 MRoPE positions. Both retain a circular buffer per request/layer.
INDEX_TAIL_BYTES_PER_SLOT = {
    "glm53f": 2 * 128 * 2,
    # hy_v4_flash/common/indexpool_cache.py:101-145 uses a 131-wide FP32 ring.
    "hy4-flash": 131 * 4,
    "qwen38-flash-next": 128 * 2 + 3 * 8,
    "qwen4-35b-a3b": 128 * 2 + 3 * 8,
}


def with_text_geometry(m: Model) -> Model:
    """Apply audited dimensions once, before artifact and runtime selection."""
    key = m.key
    if key in MAMBA_MODELS:
        pattern = LAYER_PATTERNS[key]
        # Mamba-2: V axis = intermediate channels, K axis = grouped B/C.
        # The state is [heads, head_dim, ssm_state_size]. Auto uses FP32
        # (a planning assumption for Nano Omni and packed Bolt), conv BF16.
        return replace(
            m,
            attention_layers=pattern.count("F"),
            linear_attention_layers=pattern.count("M"),
            linear_attention_heads=128 if pattern == _NEMOTRON_SUPER else 64,
            linear_attention_head_dim=64,
            linear_attention_k_heads=8,
            linear_attention_k_head_dim=128,
            linear_attention_conv_kernel=4,
            recurrent_precision="fp32",
        )
    if key.startswith("lfm2") and key in LAYER_PATTERNS:
        # LiquidAI/LFM2-700M@86f49fc9a3800c3a325b7320bde179c318062583,
        # LFM2-24B-A2B@20052c41d2a7ccca3d5325331dd54de0c4d9021e.
        # vLLM mamba_utils.py:272-281 retains kernel - 1 history positions.
        return replace(
            m,
            short_conv_state_elements=LAYER_PATTERNS[key].count("C") * m.hidden_size * (3 - 1),
            recurrent_precision="auto",
        )
    if key in {"mimo-v2.5", "mimo-v2.5-pro"}:
        # XiaomiMiMo/MiMo-V2.5@e810e497e21470fcaa726f403ecbf2c369cddb13
        # XiaomiMiMo/MiMo-V2.5-Pro@c3b82a1356f9b15a1b903d7840f5277ce5944e70
        return replace(
            m,
            kv_heads=4 if key == "mimo-v2.5" else 8,
            global_kv_heads=4 if key == "mimo-v2.5" else 8,
            local_kv_heads=8,
            global_head_dim=192,
            local_kv_head_dim=192,
            kv_value_head_dim=128,
            attention_value_head_dim=128,
        )
    if key == "nemotron35-bolt-e2b":
        return replace(m, global_head_dim=512)
    if key in {"kimi-k3", "kimi-k3.1-pro"}:
        # Pinned vLLM kimi_k3/nvidia/model.py:805-842. NoPE removes
        # rotation, but prefill retains the 64 extra query/key channels.
        return replace(m, global_head_dim=192, attention_value_head_dim=128)
    if key == "kimi-linear-48b":
        # modeling_kimi.py:393-411 uses QK=128+64 despite head_dim=72.
        return replace(m, head_dim=192, attention_value_head_dim=128)
    if key in {"qwen38-flash-next", "qwen4-35b-a3b"}:
        # QSA Auto uses BF16 independent of main KV. One K, four query heads.
        return replace(
            m,
            sparse_indexer_compression_ratio=4,
            sparse_indexer_cache_elements_per_compressed_token=128,
            sparse_indexer_cache_bytes_per_token=256,
        )
    if key in {"glm53", "glm53f", "hy4-preview", "hy4", "hy4-flash"}:
        # DSA single-key FP8 + FP32 scale from deepseek_v32/attention.py:95-103
        # and glm5next/common/attention.py:282-304. hy_v4/nvidia/attention.py:136-148
        # and hy_v4_flash/common/indexpool_cache.py use the same packed key.
        # Treat the released Hy4 runtime as a proxy for Hy4 Preview.
        return replace(
            m,
            sparse_indexer_compression_ratio=4 if key in {"glm53f", "hy4-flash"} else 1,
            sparse_indexer_cache_elements_per_compressed_token=128,
            sparse_indexer_cache_bytes_per_token=132,
        )
    if key in {"minimax3", "minimax-m3.1-flash"}:
        # models/minimax_m3/common/indexer.py:119-179 and nvidia/model.py:964.
        # The first three M3 layers are dense. M3.1 runs MSA at every layer.
        return replace(
            m,
            sparse_indexer_layers=LAYER_PATTERNS[key].count("I"),
            sparse_indexer_compression_ratio=1,
            sparse_indexer_cache_bytes_per_token=256,
        )
    return m
