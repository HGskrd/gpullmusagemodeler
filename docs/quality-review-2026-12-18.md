# Quality and runtime evidence, 18 December 2026

This follow-up to the [catalog review](catalog-audit-2026-12-18.md) starts at
`a2b1100`. It covers all 41 language models with a general quality
placeholder, including the hidden LFM3 base checkpoint. The two unpublished
local capacity estimates are reviewed separately below.

| Evidence applied to routing | Models |
|---|---:|
| General and task-specific | 9 |
| General only | 5 |
| Task-specific only | 22 |
| No matching result | 5 |

Of the 27 entries that retain the general fallback, 22 now have at least
one measured task score or a documented chat backbone proxy. The other five
retain the fallback in all domains. A language model with no general score
starts at Q 0.50 and receives the full 0.12 uncertainty discount.

## Interpreting the results

The [release inventory](../data/quality_review.py) records 14 new
[Artificial Analysis Intelligence Index](https://artificialanalysis.ai/leaderboards/models)
v5.0.2 scores and 54 task scores across 31 models. The five entries from the
9 December review retain their original dates and values. The general
routing scale maps index values 7–60 linearly to Q 0.30–0.95 and clips at
either end. The card and API preserve published values of 2, 4 and 6.
Weighted output tokens per task cannot establish total tokens over the legacy
suite. The neutral token multiplier remains 1.00 for the new scores.

The [routing calculation](../data/quality.py) subtracts
`0.12 × (1 − confidence)` from the selected quality. We use 0.65 confidence
for endpoint-to-local transfer, 0.75 for the new publisher task results and
0.55 for the two Granite chat backbones. These are planning assumptions.
They do not estimate the probability that a benchmark will reproduce.
A task score divided by 100 applies only to its named domain. Harness,
precision, effort, context length and test difficulty vary. Even within a
domain the scores are imperfect predictors. The planner retains its
weighted geometric mean and independent capability checks.

In the picker, hover over the general quality number to see which use
cases match. The quality filter checks each task profile separately.
For instance, Nemotron 3.5 Super VL has general Q 0.34 and reaches
Q 0.83 for the default repository coding mix of 70% coding, 20% reasoning
and 10% long context.

For a general chat project with one million useful tokens per day, difficulty
0.40 and a 50% minimum success rate, Kimi K3.1 Pro on seven B300s went
from Q 0.38 to 0.75. The updated scenario placed the entire workload locally
where the prior scenario placed zero. The capacity estimate stayed at 942.7
million tokens per day. This checks routing behavior only.

## Source ledger

Each model links to its pinned release. The second column links to the
independent evaluation, and task measurements link to the publisher's
protocol. A dash means no score was applied for that column. The
[regression tests](../tests/test_quality_review.py) check identity, units,
domain isolation, eligibility, and the difference between published and
effective scores.

| Release | AA | Task result or reason for excluding evidence |
|---|---:|---|
| [Apertus 1.5 70B](https://huggingface.co/swiss-ai/Apertus-v1.5-70B/blob/18af3fe329469e7ed0060e82dc0229bdb99a3af0/README.md) | — | [Apertus visual suite, 33 benchmarks 53.6](https://github.com/swiss-ai/model-cards-assets/blob/21103d638d49deaede9b07df7c2536dc0f9eb065/apertus_1.5/visual_performance_plot.png) |
| [Apertus 1.5 8B](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/blob/0be762a6a58dad2a3b3f71b2e0f46d34339fa836/README.md) | — | [Apertus visual suite, 33 benchmarks 55](https://github.com/swiss-ai/model-cards-assets/blob/21103d638d49deaede9b07df7c2536dc0f9eb065/apertus_1.5/visual_performance_plot.png) |
| [Reflection Beam 1.0 501B-A23B](https://huggingface.co/reflection/Beam-1.0-501B-A23B/blob/78f8f654d40a40919b8e9954b40dd879ecb9a692/README.md) | [18](https://artificialanalysis.ai/models/reflection-beam) | [GPQA Diamond, BF16 90.6 · SWE-bench Verified, BF16 81.6 · LongBench v2, BF16 67.5](https://huggingface.co/reflection/Beam-1.0-501B-A23B/blob/78f8f654d40a40919b8e9954b40dd879ecb9a692/README.md) |
| [Nemotron Labs Dory 1.0 4B (2 loops)](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8/blob/bba10abb88a8940f85bb9ef2ae6814b156142ab4/README.md) | — | [GPQA Diamond, two loops, no tools 72.41 · SWE-bench Verified, two loops 59.5](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8/blob/bba10abb88a8940f85bb9ef2ae6814b156142ab4/README.md) |
| [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/README.md) | [4](https://artificialanalysis.ai/models/gpt-oss-120b) | [GPQA Diamond, high effort, no tools 80.1](https://deploymentsafety.openai.com/gpt-oss/post-training-for-reasoning-and-tool-use) |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/README.md) | — | [GPQA Diamond, high effort, no tools 71.5](https://deploymentsafety.openai.com/gpt-oss/post-training-for-reasoning-and-tool-use) |
| [Granite Switch4.1 30B Chat](https://huggingface.co/ibm-granite/granite-switch-4.1-30b/blob/d0a8805f1c0348f17c0ccb8f7352f149b80103b4/README.md) | — | [Granite 4.1 30B backbone, GPQA, 0-shot CoT 45.76 · Granite 4.1 30B backbone, MMMLU, 5-shot 73.71](https://huggingface.co/ibm-granite/granite-4.1-30b/blob/4fae6278f7132abf5e971f9de49ebbad09c54cce/README.md) |
| [Granite Switch4.1 8B Chat](https://huggingface.co/ibm-granite/granite-switch-4.1-8b/blob/83a46a256ecda57e9e89e0f688b7c4ed20f35713/README.md) | — | [Granite 4.1 8B backbone, GPQA, 0-shot CoT 41.96 · Granite 4.1 8B backbone, MMMLU, 5-shot 64.84](https://huggingface.co/ibm-granite/granite-4.1-8b/blob/1504002f650e656a0a3789d99574df12e3e94ed0/README.md) |
| [Hy-Memory 30B-A3B](https://huggingface.co/tencent/Hy-Memory-30B-A3B/blob/64a460a94d5498b7316fb02395c72d01c47a7347/README.md) | — | The 55.49 cross-harness mean evaluates the memory writer on a 20% subsample with a separate answer model. |
| [Hy4 770B-A49B](https://huggingface.co/tencent/Hy4/blob/c10c0de5b6f850703fb0a90e65d1c32b558b9167/README.md) | [35](https://artificialanalysis.ai/models/tencent-hy4) | — |
| [Inkling 2 Mini 26B-A3.4B (3 loops)](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/b85c3cfa615fc413cc9af3379f491b963f3b586a/README.md) | [20](https://artificialanalysis.ai/models/inkling-2-mini) | [MMMU Pro, standard 10 74.9 · LongBench v2 66.9](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/b85c3cfa615fc413cc9af3379f491b963f3b586a/README.md) |
| [Inkling 2 Small 594B-A17B](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/README.md) | [31](https://artificialanalysis.ai/models/inkling-2-small) | [MMMU Pro, standard 10 81.6 · LongBench v2 70.6](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/README.md) |
| [Kimi K3.1 Pro 2.78T-A104B](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/6d0a0202956796543364d666ab19c6ad1a494ee1/README.md) | [47](https://artificialanalysis.ai/models/kimi-k3-1-pro) | [GPQA Diamond, max effort 94.2 · MMMU-Pro, max effort, no Python 84.1](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/6d0a0202956796543364d666ab19c6ad1a494ee1/README.md) |
| [Kolibri 1 78B-A3.46B](https://huggingface.co/Aleph-Alpha/Kolibri-1/blob/5bb7075ba22db733e3834b1c71d2245537cc14ed/README.md) | — | [GPQA Diamond, English 84.3](https://huggingface.co/Aleph-Alpha/Kolibri-1/blob/5bb7075ba22db733e3834b1c71d2245537cc14ed/README.md) |
| [LFM 2.5 24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/blob/1769516ac588c4c558089c94f27d96b0dc67b183/README.md) | — | [GPQA Diamond 74.42 · SWE-bench Verified, OpenCode 51](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/blob/1769516ac588c4c558089c94f27d96b0dc67b183/README.md) |
| [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/40ebe0aa6662c9d40389c2f5d565b6a2c6aebacd/README.md) | [6](https://artificialanalysis.ai/models/lfm3-1-7b) | [GPQA Diamond 63.37 · SWE-bench Verified, OpenCode 43.4](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/40ebe0aa6662c9d40389c2f5d565b6a2c6aebacd/README.md) |
| [LFM3 1.7B Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/545fc8f4c7b5fa9f405105274cd29c4f8f44b526/README.md) | — | The pre-trained base cannot inherit the post-trained instruction model's result. |
| [LFM3 Audio 2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B/blob/9d49701c372d6011d900f6abb40c6b296fb706dd/README.md) | — | VoiceBench 73.13 measures audio input with text output. It does not measure text-only routing quality. |
| [LFM3 Omni 2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/ce2458cbce4ad970f92032ed94e3d18d30b04f9c/README.md) | — | [MMMU-Pro, vision setting 27.28](https://huggingface.co/LiquidAI/LFM3-Omni-2B/blob/ce2458cbce4ad970f92032ed94e3d18d30b04f9c/README.md) |
| [LFM3 VL 2B](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/f83d2b0a2296aaa277f394990a9b8b949ddf9691/README.md) | [2](https://artificialanalysis.ai/models/lfm3-vl-2b) | [MMMU-Pro, thinking, 10 options 45.7](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/f83d2b0a2296aaa277f394990a9b8b949ddf9691/README.md) |
| [Ling 3.1 Flash 560B-A25B](https://huggingface.co/inclusionAI/Ling-3.1-flash/blob/276cca72bbd8b95693032848bfd638460b529b8b/README.md) | — | [SWE-bench Multilingual 88.5](https://huggingface.co/inclusionAI/Ling-3.1-flash/blob/276cca72bbd8b95693032848bfd638460b529b8b/README.md) |
| [Ling 3.2 Air 124B-A5.5B](https://huggingface.co/inclusionAI/Ling-3.2-air/blob/ff099487f6f57165e6fa9386ad61fddfafc78b76/README.md) | [23](https://artificialanalysis.ai/models/ling-3-2-air) | — |
| [Mellum 2.1 Thinking 12B-A2.5B](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking/blob/92ddae9fc7665e9f801d141d2e5a6b2caf2460c4/README.md) | — | [GPQA Diamond 64.6 · SWE-bench Verified 47](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking/blob/92ddae9fc7665e9f801d141d2e5a6b2caf2460c4/README.md) |
| [MiMo V2.6 Distill Qwen 9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B/blob/2367e865d009c13ac81713a2878291d33ab28177/README.md) | — | [SWE Verified, SFT, avg@3 61.1](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B/blob/2367e865d009c13ac81713a2878291d33ab28177/README.md) |
| [MiMo V2.6 Flash RL 310B-A15B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/dcd3fd83fb181622fbc606fbb1709901982a62c2/README.md) | — | The final MiMo V2.6 evaluation does not isolate the earlier RL checkpoint from subsequent distillation. |
| [MiMo V2.6 Pro RL 1.02T-A42B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/b61f21852680ee02a29e946e18cf8697f4844061/README.md) | — | The final MiMo V2.6 evaluation does not isolate the earlier RL checkpoint from subsequent distillation. |
| [MiniMax M3.1 Flash 428B-A23B](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/262ae6830934f3512211081b8a3f16425b93a239/README.md) | [29](https://artificialanalysis.ai/models/minimax-m3-1-flash) | — |
| [Mistral Large 4 1T-A52B](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/af26e7869af601441d5cdf75a1272469ddc3d059/README.md) | [26](https://artificialanalysis.ai/models/mistral-large-4) | — |
| [Mistral Small 3.2 24B](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/95a6d26c4bfb886c58daf9d3f7332c857cb27b43/README.md) | — | [GPQA Diamond, 5-shot CoT 46.13 · MMMU 62.5](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/95a6d26c4bfb886c58daf9d3f7332c857cb27b43/README.md) |
| [Muse Spark Open 816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/blob/0fb02478b02565b2ce7fc57e6051c91172774ac9/README.md) | [25](https://artificialanalysis.ai/models/muse-spark-open) | — |
| [Nanbeige 4.3 33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/84c54883993f9053b058f95ddc8f591b203e92bf/README.md) | [20](https://artificialanalysis.ai/models/nanbeige4-3-33b) | [GPQA Diamond, preserve_thinking 89.5](https://huggingface.co/Nanbeige/Nanbeige4.3-33B/blob/84c54883993f9053b058f95ddc8f591b203e92bf/README.md) |
| [Nemotron 3.5 Bolt 74B-A9B 24GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB/blob/c6cc2e8ffa353403213d6b9b18aaf8eb684d705a/README.md) | — | [GPQA Diamond, IQ2 86.43 · AA-LCR, IQ2 64.06](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB/blob/c6cc2e8ffa353403213d6b9b18aaf8eb684d705a/README.md) |
| [Nemotron 3.5 Bolt E2B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/blob/a72c56a64fbff24246ca8ffb44e7e445c1d08631/README.md) | — | [LongBench v2, 48K, BF16 41.56](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/blob/a72c56a64fbff24246ca8ffb44e7e445c1d08631/README.md) |
| [Nemotron 3.5 Bolt E4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/blob/45cdd367821cb229f1484dfa665954f738f710dc/README.md) | — | [LongBench v2, 48K, BF16 50.5](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/blob/45cdd367821cb229f1484dfa665954f738f710dc/README.md) |
| [Nemotron 3.5 Super VL 120B-A12B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/1f8953f7f0935358e3605150d22bc15df062061c/README.md) | [14](https://artificialanalysis.ai/models/nemotron-3-5-super-vl) | [GPQA Diamond, BF16 89.52 · LiveCodeBench v6, BF16 88.22 · AA-LCR v1.1, BF16 68.62 · MMLU-ProX, BF16 76.91](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/1f8953f7f0935358e3605150d22bc15df062061c/README.md) |
| [Recursive Flint 40B-A2.5B](https://huggingface.co/RecursiveSI/flint/blob/2a247be0c0aec895ccb0ac7ca92229ec6df37288/README.md) | — | [SWE-bench Verified, mini-swe-agent, mean pass@1 74.2](https://huggingface.co/RecursiveSI/flint/blob/2a247be0c0aec895ccb0ac7ca92229ec6df37288/README.md) |
| [Ternary Bonsai 2 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/blob/b072e1d3b35a0a630cece372c2127528e0994386/README.md) | — | [LiveCodeBench 90.07 · MMMU-Pro 75.49](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/blob/b072e1d3b35a0a630cece372c2127528e0994386/README.md) |
| [Ternary Bonsai 2 2B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/blob/683f7be2629342a50987627b40881e54761a2430/README.md) | — | [GPQA Diamond 39.6 · MMMU Pro 50.23](https://prismml.com/news/bonsai-2-family) |
| [Ternary Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf/blob/8d6557168168f91ea6697a4a49ed2ef622b53adb/README.md) | — | [GPQA Diamond 63.84 · MMMU Pro 64.86](https://prismml.com/news/bonsai-2-family) |
| [Ternary Bonsai 2 9B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/blob/5b2abb02362efbed46bbe204014b02837778b2c2/README.md) | — | [GPQA Diamond 69.9 · MMMU Pro 68.73](https://prismml.com/news/bonsai-2-family) |
| [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/README.md) | — | [GPQA Diamond, thinking 87.7 · SWE-bench Verified 75.6 · AA-LCR, thinking 76 · MMMU-Pro, thinking 77.6](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/README.md) |

### Identity checks

- The [Ling evaluation table](https://cdn-uploads.huggingface.co/production/uploads/678143d4ddb1f1ce16daca8e/VNCYlkUqCCY-QN-_dAmy0.png)
  identifies the original 3.1 Flash. A later 1019 endpoint did not supply its general score.
- Dory uses the two-loop column. Bolt 74B uses IQ2. The smaller
  [Bonsai 2 models](https://prismml.com/news/bonsai-2-family) use the
  ternary values before the slash. The full-precision baselines and retention
  percentages are excluded.
- The [MiMo technical report, section 5.6](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/b61f21852680ee02a29e946e18cf8697f4844061/MiMo_V2_6_technical_report.pdf)
  describes additional distillation before its final results. The RL entries
  require measurements specific to the earlier training stage.
- IBM's [8B](https://huggingface.co/ibm-granite/granite-switch-4.1-8b/blob/83a46a256ecda57e9e89e0f688b7c4ed20f35713/BUILD.md)
  and [30B](https://huggingface.co/ibm-granite/granite-switch-4.1-30b/blob/d0a8805f1c0348f17c0ccb8f7352f149b80103b4/BUILD.md)
  build manifests identify the chat backbones but omit their exact revisions.
  Only chat inherits the two backbone task scores. The decision aliases
  keep their own profiles. Ordinary chat assumes the runtime skips inactive
  adapters. Both adapter banks remain resident, and the tied vocabulary
  includes three extra rows of 4,096 BF16 elements. On one H100 with a
  2,048-token prompt and 128 generated tokens, single-user decode estimates
  changed from 141.76 to 145.06 tokens/s for 8B and from 41.77 to 42.57
  for 30B. Resident payloads stayed at 17.554 and 59.981 GB, respectively.
  The separate decision profiles returned the same throughput in both runs.

## Unpublished local capacity

247 of 249 entries have a pinned artifact. The remaining two stay available
only for manual scenarios. Automatic placement and swap suggestions exclude both.

- [Mistral Medium 3.1](https://docs.mistral.ai/models/mistral-medium-3-1-25-08)
  lists a 128K window. Mistral [retired the endpoint](https://docs.mistral.ai/models)
  on 31 August 2026. Its [current AA page](https://artificialanalysis.ai/models/mistral-medium-3-1)
  has no comparable general result. The previous index and verbosity values
  remain historical proxies. General confidence is reduced to 0.50.
- [Cohere Embed v4.0](https://docs.cohere.com/docs/cohere-embed) documents
  128,000 input tokens and 1,536 default output dimensions.
  [Cohere's ViDoRe V3 comparison](https://cohere.com/blog/embed-5)
  reports 77.0 for Embed 4. The chart uses 0.77 in place of its 0.60
  placeholder and identifies the visual document protocol. This does not
  validate a local 1B encoder proxy, text retrieval quality on BEIR, or visual
  input speed.

## Single-GPU runtime checks

[PrismML's plain decoding table](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/README.md#plain-decoding)
reports Ternary Bonsai 2.5 27B PTQ1_0 on its llama.cpp build with flash
attention enabled and speculation disabled. The prefill and decode probes
run separately, with one sequence,
five repetitions and two order-swapped runs. All rates below are tokens/s.
Planner columns use default efficiencies and the generic runtime.

| GPU | Published prefill, 2,048 | Planner prefill | Published decode, 128 | Planner decode |
|---|---:|---:|---:|---:|
| A100 | 1,405 | 3,668 | 107 | 239.5 |
| B200 | 3,228 | 26,450 | 192 | 939.7 |
| H100 | 2,987 | 11,626 | 186 | 393.5 |
| H200 | 2,962 | 11,626 | 189 | 563.8 |
| L40S | 3,018 | 4,256 | 95 | 101.5 |
| RTX 4090 | 3,452 | 1,941 | 112 | 118.4 |
| RTX 5090 | 4,198 | 2,463 | 163 | 210.5 |

The [reference calculation](../presentation/benchmark_reference.py)
recomputes the planner rates with the selected efficiencies. Decode starts
with an empty cache. Comparisons are suppressed for other artifacts, multiple
devices, speculative decoding, alternate runtime or cache settings, and
ambiguous GPU variants. The publisher does not identify every board variant
or driver. Differences can run in either direction, so the planner applies
no correction to the workload forecast.

For deployment decisions, collect repeated end-to-end requests/s on the
target runtime, checkpoint, driver, GPU topology and request mix. Use unique
run IDs and reserve independent runs for the [holdout check](decision-analysis.md#calibration).
An isolated tokens/s probe cannot supply the requests/s in that workflow.
