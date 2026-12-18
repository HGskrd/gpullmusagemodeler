# Catalog review, 18 December 2026

The review started at `da53114`. It covers 249 local entries, 48 hosted
identities and 19 archived keys. Local entries comprise 127 language models,
41 embedding models, 40 decision models and 41 speech models. The picker
shows 234. Fifteen historical entries remain available to saved scenarios.

## What the sources establish

[Architecture sources](../data/model_sources.py) and the
[checkpoint inventories](../data/text_checkpoints.py) identify the release
used for each model. Of the 249 local entries, 247 have a native artifact
pinned to a repository revision. These include 229 safetensors, 10 PyTorch,
five GGUF and three NeMo entries. For safetensors, payload sizes exclude
headers. A package size can include serialization overhead. The
[package entries](../data/catalog.py) disclose when the BF16 load is inferred
from the nominal parameter count. A pinned file alone cannot establish
the runtime memory footprint, available kernels or attainable speed.

[Mistral Medium 3.1](https://docs.mistral.ai/models/mistral-medium-3-1-25-08)
and [Cohere Embed v4.0](https://docs.cohere.com/v1/docs/cohere-embed) have
no public local checkpoint in this review. Their local entries are
hypothetical, available manually and excluded from automatic selection and
swap recommendations. Archived keys have separate source revisions. Imports
either migrate to the documented successor or report the required choice.

## How a request is costed

1. **Load the deployment.** File bytes, resident accelerator bytes, host tables
   and bytes read by a forward pass are separate quantities. Text-only work
   skips identified inactive towers. An untied input table requires a row
   lookup. The output projection still runs. For example, the
   [Flash 0731 release](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/README.md#L114)
   already includes DSpark. The native load stays at 166,878,536,440 bytes
   with speculation on or off. Executing DSpark still costs time and cache.
2. **Check the full request.** Apply prompt, expanded output, combined and
   drafter limits, then check whether the request can fit a slot. The
   [Bolt E2B card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16)
   gives separate 64K input and output limits. The planner uses 65,536 for
   each and a combined positional limit of 131,072. Image eligibility
   covers routing only. Supply converted token counts for media.
3. **Reserve state on each device.** Use the heaviest pipeline stage for
   capacity, account for replicated latent attention and index buffers, and
   shard ordinary KV heads only where supported. The
   [layer schedules](../data/text_geometry.py) distinguish full, windowed,
   sparse and recurrent blocks. Gemma shares some projection weights while
   [vLLM keeps separate K and V](https://github.com/vllm-project/vllm/blob/5d3e67d5f2f52808c5f42c7b0c4b22bd0c1ad5be/vllm/model_executor/models/gemma4.py#L659-L686).
   [RWKV](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/rwkv_v7_demo_fast.py#L100-L102)
   includes two time shifts and a matrix state. Speculative rollback space
   depends on runtime. The generic profile does not assume every vLLM buffer.
4. **Read the relevant keys.** Sparse layers scan index rows and gather
   selected keys. All retained rows count toward memory. For DeepSeek V4
   Flash, the 43 target layers contain two local, 21 fourfold and 20
   128-fold compression layers. At 131,072 tokens the conservative packed
   layout uses 507,874,304 bytes. That is 584 bytes per main row, including a
   128-token live window per layer, plus 132 bytes per fourfold index row.
   Page alignment and allocator workspace vary by backend.
5. **Charge new queries.** With a cached prefix of length P and S fresh
   tokens, ordinary causal attention accesses S × P + S × (S + 1) / 2 pairs
   per head. The sparse estimate budgets the visible index scan. A full
   hit on a nonempty prompt reserves one position to recompute logits.
   For a batch of N positions selecting k of E experts independently, each
   expert absent from the first position is read with probability
   1 − (1 − k/E)^(N − 1). The pool is bounded by the remaining eligible
   weight bytes. Real routing correlations need traces.
6. **Verify drafts.** All 164 selectable profiles resolve individually.
   Generic and vLLM verification budget the sampled position alongside the
   draft proposals. Seven profiles already included it. Independent
   [drafters](../engine/inference/drafting.py) pay for their own prompt,
   cache, weight traffic and compute where applicable. Mistral 5 retains
   its hybrid schedule. Legacy Qwen draft selections map to the 4B model.
   The unsupported SOV speech draft is disabled.

## Single-pass and speech workloads

[Forward timing](../engine/inference/forward.py) adds dependent stages for
isolated latency and uses the bottleneck for the interval between batches
in a filled pipeline. Four BF16 activation planes, recurrent state and
output vectors contribute to scratch. The
[SPECTER3 eager-attention path](https://huggingface.co/allenai/specter3-small#hardware-requirements)
also reserves BF16 scores and FP32 softmax buffers. Embedding wrappers use
their own query, document and extended limits. Decisions generate no tokens.

[Speech profiles](../data/asr_support.py) distinguish new encoder frames,
left context, recurrent or convolution state, and transcript work. Offline
clip capacity and simultaneous live streams have different units. For
Nemotron 3.5 streaming ASR, the planner applies
[NVIDIA's 560 ms reference](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/resolve/ea30d66debe3740a08b573244286791d423d6b3e/throughput_vs_chunk.png)
as a 1,500-stream ceiling only for one H100 per BF16 replica. Exact runtime
settings are incomplete. Transcript rates and unpublished component splits
remain estimates.

## Routing and verification

[Hosted terms](hosted-api-audit-2026-12-18.md) cover pricing dates,
redirects, service tiers, cache rules and unavailable demand. The interactive
planner groups requests with the same eligible deployments for throughput.
The detailed study estimates each shape. Both test request eligibility before
booking capacity. A model can fit the weights and still reject a long request.

The checks below compare the original and updated planner on the same inputs.
The single-device examples use 90% memory utilization and 4 GB of runtime
reserve per GPU. Each number is a planning estimate.

| Scenario | At da53114 | After review |
| --- | ---: | ---: |
| Gemma 4 12B Unified, H100 BF16, 32,768 mean resident tokens | 99 slots | 49 slots |
| Gemma 4 31B, H100 BF16, 10M useful tokens/day, 87.5% prefix reuse | 265.5M tokens/day capacity | 113.4M tokens/day capacity |
| SPECTER3-small, RTX 4090 BF16, 32,768 tokens | 62 inputs | No fit |
| StartLux Decision v1.1 0.8B Instant, four H100s, PP4, 512 tokens, batch one | 0.363 ms | 0.813 ms |
| Nemotron 3.5 ASR Streaming, H100 BF16, 560 ms | 11,891 streams | 1,500 streams |

Regression tests cover [prefixes and routing](../tests/test_prompt_routing.py),
[cache geometry](../tests/test_text_cache_geometry.py),
[weight accounting](../tests/test_text_checkpoints.py),
[drafts](../tests/test_draft_profiles.py),
[forward-only models](../tests/test_forward_only_audit.py),
[speech](../tests/test_realtime_capacity.py) and
[API pricing](../tests/test_hosted_pricing.py). Every local entry produced
a bounded workload estimate. Six hidden RWKV entries, four Tiny Aya variants
and Croissant exceed their context limits on the default placement workload.

No new quality measurements, provider inference calls or GPU benchmarks
were used. Keep placeholder quality scores, estimates of unpublished
architectures, hypothetical casts and unmeasured runtime assumptions separate
from release evidence. [Calibrate](calibration-benchmark.md) on the intended
device, serving software and traffic distribution before procuring hardware.
