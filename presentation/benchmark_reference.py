"""Comparable published probes, kept separate from serving-capacity estimates."""

from data import GPU
from domain.assignments import ModelAssignment
from domain.configuration import PlannerState
from engine.inference.decode import _compute_decode_core
from engine.inference.prefill import compute_prefill

# PrismML's Plain Decoding table, checked 2026-12-18. Each pair is the PTQ1_0
# column for (pp2048, tg128), in tokens/s. The RTX PRO 6000 variant is unspecified.
_BONSAI_REPO = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"
_REVISION = "28a7093cc25bc151cc2b284c5570f12ce343fdcf"
_PLAIN_PTQ = {
    "H100": (2987, 186),
    "H200": (2962, 189),
    "B200": (3228, 192),
    "A100": (1405, 107),
    "RTX5090": (4198, 163),
    "RTX4090": (3452, 112),
    "L40S": (3018, 95),
}


def runtime_reference(state: PlannerState, am: ModelAssignment, gpu: GPU | None) -> dict | None:
    """Compare single-sequence phases using this scenario's efficiencies.

    llama-bench runs prompt processing and generation independently. The
    planner's distribution buckets cannot express a zero-prompt decode.
    """
    if (
        am.model_key != "ternary-bonsai-2.5-27b"
        or am.artifact_id != f"hf:{_BONSAI_REPO}@{_REVISION}"
        or not gpu
        or gpu.key not in _PLAIN_PTQ
        or (am.gpu_count, am.tp, am.pp, am.dp, am.prefill_tp, am.prefill_pp, am.prefill_dp)
        != (1,) * 7
        or am.spec_method != "off"
        or am.serving_runtime != "generic"
        or am.execution_backend not in {"auto", "legacy"}
        or am.kv_precision not in {"auto", "legacy"}
        or am.recurrent_precision not in {"auto", "legacy"}
    ):
        return None

    model = am.model
    prefill = compute_prefill(
        model,
        1,
        1,
        1,
        1,
        2048,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        state.prefill_efficiency,
    )
    decode = _compute_decode_core(
        model,
        1,
        1,
        1,
        1,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        0,
        128,
        state.decode_efficiency,
    )
    if prefill is None or decode is None:
        return None

    pp, tg = _PLAIN_PTQ[gpu.key]
    return {
        "source": f"https://huggingface.co/{_BONSAI_REPO}/blob/{_REVISION}/README.md#plain-decoding",
        "checked": "2026-12-18",
        "runtime": "PrismML llama.cpp",
        "gpu": gpu.key,
        "prefill_2048": {"published_tps": pp, "estimated_tps": prefill.tps},
        "decode_128": {"published_tps": tg, "estimated_tps": decode.per_user_tps},
        "summary": (
            f"PrismML llama.cpp on one {gpu.key}, PTQ1_0, batch 1, flash attention on, no speculation. "
            f"Published and planner rates in tokens/s for separate probes. "
            f"Prefill (2,048 tokens) {pp:,} vs {prefill.tps:,.0f}. "
            f"Decode (128 tokens, empty cache) {tg:,} vs {decode.per_user_tps:,.0f}. "
            "These measurements do not adjust the forecast."
        ),
    }
