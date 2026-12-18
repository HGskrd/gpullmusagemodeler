"""Release-specific evidence checked 2026-12-18. See docs/quality-review-2026-12-18.md."""

from dataclasses import dataclass

from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES


@dataclass(frozen=True)
class ReleaseScore:
    score: float
    evaluation: str
    slug: str
    checked: str = "2026-12-18"
    version: str = "5.0.2"

    @property
    def source(self) -> str:
        return f"https://artificialanalysis.ai/models/{self.slug}"


# Preserve the displayed score even below the routing scale's floor. The current
# AA output-token metric is per task, not the legacy total over the entire suite.
# Never infer a provider, weight precision or local inference speed from a score.
RELEASE_SCORES = {
    "amazon-ergo": ReleaseScore(38, "Amazon Bedrock", "amazon-ergo", "2026-12-09"),
    "hy4-flash": ReleaseScore(24, "Tencent API", "tencent-hy4-flash", "2026-12-09"),
    "ling32-flash": ReleaseScore(33, "inclusionAI API", "ling-3-2-flash", "2026-12-09"),
    "minicpm5-15b-a2.5b": ReleaseScore(11, "OpenBMB endpoint", "minicpm5-15b-a2-5b", "2026-12-09"),
    "qwen4-35b-a3b": ReleaseScore(25, "Alibaba Cloud, xhigh effort", "qwen4-35b-a3b", "2026-12-09"),
    "beam-1.0-501b-a23b": ReleaseScore(18, "Beam 1.0", "reflection-beam"),
    "gpt-oss-120b": ReleaseScore(4, "gpt-oss-120b, high effort", "gpt-oss-120b"),
    "hy4": ReleaseScore(35, "Tencent Hy4", "tencent-hy4"),
    "inkling-2-mini": ReleaseScore(20, "Inkling 2 Mini", "inkling-2-mini"),
    "inkling-2-small": ReleaseScore(31, "Inkling 2 Small", "inkling-2-small"),
    "kimi-k3.1-pro": ReleaseScore(47, "Kimi K3.1 Pro", "kimi-k3-1-pro"),
    "lfm3-1.7b": ReleaseScore(6, "LFM3-1.7B", "lfm3-1-7b"),
    "lfm3-vl-2b": ReleaseScore(2, "LFM3-VL-2B", "lfm3-vl-2b"),
    "ling32-air": ReleaseScore(23, "Ling-3.2-air", "ling-3-2-air"),
    "minimax-m3.1-flash": ReleaseScore(29, "MiniMax-M3.1-Flash", "minimax-m3-1-flash"),
    "mistral-large-4": ReleaseScore(26, "Mistral Large 4, high effort", "mistral-large-4"),
    "muse-spark-open-816b-a42b": ReleaseScore(
        25, "Muse Spark Open, xhigh effort", "muse-spark-open"
    ),
    "nanbeige43-33b": ReleaseScore(20, "Nanbeige4.3-33B", "nanbeige4-3-33b"),
    "nemotron35-super-vl": ReleaseScore(14, "Nemotron 3.5 Super VL", "nemotron-3-5-super-vl"),
}


def pinned_card(key: str) -> str:
    item = OPEN_MODEL_ARCHITECTURE_SOURCES[key]
    return f"{item.repository}/blob/{item.revision}/README.md"


# Scores are percentages under the named protocol. No invented aggregate or
# conversion between different coding, vision, or context suites.
_OPENAI = "https://deploymentsafety.openai.com/gpt-oss/post-training-for-reasoning-and-tool-use"
_APERTUS = "https://github.com/swiss-ai/model-cards-assets/blob/21103d638d49deaede9b07df7c2536dc0f9eb065/apertus_1.5/visual_performance_plot.png"
_BONSAI = "https://prismml.com/news/bonsai-2-family"
# The Switch BUILD.md files identify these chat backbones. No adapter results
# are transferred. The base revision inside the wrapper is not specified.
CHAT_BACKBONE_SOURCES = {
    "granite-switch-4.1-8b": "https://huggingface.co/ibm-granite/granite-4.1-8b/blob/1504002f650e656a0a3789d99574df12e3e94ed0/README.md",
    "granite-switch-4.1-30b": "https://huggingface.co/ibm-granite/granite-4.1-30b/blob/4fae6278f7132abf5e971f9de49ebbad09c54cce/README.md",
}
DOMAIN_SOURCES = {
    **CHAT_BACKBONE_SOURCES,
    "apertus15-8b": _APERTUS,
    "apertus15-70b": _APERTUS,
    "gpt-oss-20b": _OPENAI,
    "gpt-oss-120b": _OPENAI,
    "ternary-bonsai-2-2b": _BONSAI,
    "ternary-bonsai-2-4b": _BONSAI,
    "ternary-bonsai-2-9b": _BONSAI,
}
DOMAIN_RESULTS: dict[str, dict[str, tuple[float, str]]] = {
    "apertus15-8b": {"vision": (55.0, "Apertus visual suite, 33 benchmarks")},
    "apertus15-70b": {"vision": (53.6, "Apertus visual suite, 33 benchmarks")},
    "beam-1.0-501b-a23b": {
        "reasoning": (90.6, "GPQA Diamond, BF16"),
        "coding": (81.6, "SWE-bench Verified, BF16"),
        "long_context": (67.5, "LongBench v2, BF16"),
    },
    "dory1-4b-2loop": {
        "reasoning": (72.41, "GPQA Diamond, two loops, no tools"),
        "coding": (59.5, "SWE-bench Verified, two loops"),
    },
    "gpt-oss-20b": {"reasoning": (71.5, "GPQA Diamond, high effort, no tools")},
    "gpt-oss-120b": {"reasoning": (80.1, "GPQA Diamond, high effort, no tools")},
    "granite-switch-4.1-8b": {
        "reasoning": (41.96, "Granite 4.1 8B backbone, GPQA, 0-shot CoT"),
        "multilingual": (64.84, "Granite 4.1 8B backbone, MMMLU, 5-shot"),
    },
    "granite-switch-4.1-30b": {
        "reasoning": (45.76, "Granite 4.1 30B backbone, GPQA, 0-shot CoT"),
        "multilingual": (73.71, "Granite 4.1 30B backbone, MMMLU, 5-shot"),
    },
    "inkling-2-mini": {
        "vision": (74.9, "MMMU Pro, standard 10"),
        "long_context": (66.9, "LongBench v2"),
    },
    "inkling-2-small": {
        "vision": (81.6, "MMMU Pro, standard 10"),
        "long_context": (70.6, "LongBench v2"),
    },
    "kimi-k3.1-pro": {
        "reasoning": (94.2, "GPQA Diamond, max effort"),
        "vision": (84.1, "MMMU-Pro, max effort, no Python"),
    },
    "kolibri-1-78b-a3.46b": {"reasoning": (84.3, "GPQA Diamond, English")},
    "lfm2.5-24b-a2b": {
        "reasoning": (74.42, "GPQA Diamond"),
        "coding": (51, "SWE-bench Verified, OpenCode"),
    },
    "lfm3-1.7b": {
        "reasoning": (63.37, "GPQA Diamond"),
        "coding": (43.4, "SWE-bench Verified, OpenCode"),
    },
    "lfm3-vl-2b": {"vision": (45.7, "MMMU-Pro, thinking, 10 options")},
    "ling31-flash-560b-a25b": {"coding": (88.5, "SWE-bench Multilingual")},
    "lfm3-omni-2b": {"vision": (27.28, "MMMU-Pro, vision setting")},
    "mellum2.1-12b-a2.5b-thinking": {
        "reasoning": (64.6, "GPQA Diamond"),
        "coding": (47, "SWE-bench Verified"),
    },
    "mimo-v2.6-distill-qwen-9b": {"coding": (61.1, "SWE Verified, SFT, avg@3")},
    "ms32": {
        "reasoning": (46.13, "GPQA Diamond, 5-shot CoT"),
        "vision": (62.5, "MMMU"),
    },
    "nanbeige43-33b": {"reasoning": (89.5, "GPQA Diamond, preserve_thinking")},
    "nemotron35-bolt-74b": {
        "reasoning": (86.43, "GPQA Diamond, IQ2"),
        "long_context": (64.06, "AA-LCR, IQ2"),
    },
    "nemotron35-bolt-e2b": {"long_context": (41.56, "LongBench v2, 48K, BF16")},
    "nemotron35-bolt-e4b": {"long_context": (50.50, "LongBench v2, 48K, BF16")},
    "nemotron35-super-vl": {
        "reasoning": (89.52, "GPQA Diamond, BF16"),
        "coding": (88.22, "LiveCodeBench v6, BF16"),
        "long_context": (68.62, "AA-LCR v1.1, BF16"),
        "multilingual": (76.91, "MMLU-ProX, BF16"),
    },
    "recursive-flint-40b-a2.5b": {
        "coding": (74.2, "SWE-bench Verified, mini-swe-agent, mean pass@1")
    },
    "ternary-bonsai-2-2b": {
        "reasoning": (39.6, "GPQA Diamond"),
        "vision": (50.23, "MMMU Pro"),
    },
    "ternary-bonsai-2-4b": {
        "reasoning": (63.84, "GPQA Diamond"),
        "vision": (64.86, "MMMU Pro"),
    },
    "ternary-bonsai-2-9b": {
        "reasoning": (69.9, "GPQA Diamond"),
        "vision": (68.73, "MMMU Pro"),
    },
    "ternary-bonsai-2-27b": {
        "coding": (90.07, "LiveCodeBench"),
        "vision": (75.49, "MMMU-Pro"),
    },
    "ternary-bonsai-2.5-27b": {
        "reasoning": (87.7, "GPQA Diamond, thinking"),
        "coding": (75.6, "SWE-bench Verified"),
        "long_context": (76, "AA-LCR, thinking"),
        "vision": (77.6, "MMMU-Pro, thinking"),
    },
}


# No compatible routing measurement. Explain the exclusion rather than applying
# an unrelated score to every request.
_MIMO_RL = (
    "The final MiMo V2.6 evaluation does not isolate the earlier RL checkpoint "
    "from subsequent distillation."
)
UNMATCHED_EVIDENCE = {
    "mimo-v2.6-pro-rl": _MIMO_RL,
    "mimo-v2.6-flash-rl": _MIMO_RL,
    "lfm3-1.7b-base": "The pre-trained base cannot inherit the post-trained instruction model's result.",
    "lfm3-audio-2b": "VoiceBench 73.13 measures audio input with text output. It does not measure text-only routing quality.",
    "hy-memory-30b-a3b": "The 55.49 cross-harness mean evaluates the memory writer on a 20% subsample with a separate answer model.",
}
