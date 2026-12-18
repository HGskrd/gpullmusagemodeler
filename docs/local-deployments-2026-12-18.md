# Local model deployments · 18 December 2026

In **+ Add model**, open **Weights** to see how individual checkpoints fit the
current workload and to choose a build. **Published weights** prioritizes
pinned releases. An estimated conversion assumes someone can produce and
serve that format. Even a released checkpoint can require a custom loader.

## DGX Spark

The table uses 128 GB per machine and a 4 GB base runtime allowance, with
additional scratch for tensor parallelism. The per-device total includes
resident weights, runtime, fixed allocations and the entire reserved KV pool.
The cap column shows a usable planner setting. The default stays at 90%.
Each row links to its deployment instructions. Stream counts are upper bounds
for a single copy and all streams share the stated number of cache positions.

| Release | Sparks | Cap | GB per Spark | KV positions per copy | Streams |
|---|---:|---:|---:|---:|---:|
| [DeepSeek V4.1 Flash 1017](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/c7f2b85100f0a7b099c92a4e21825e30d93c9c51) | 2 | 90% | 111.92 | 1,048,576 | 4 |
| [DeepSeek V4.1 Flash 1214](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/e3571c7a4017cc47455e8a69ea9649f9c5df6448) | 2 | 90% | 113.72 | 1,572,864 | 4 |
| [DeepSeek V4.1 Flash 1214 · native DSGB10](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/b338f887fa36a5d562d135f04c4b956a63e9d636) | 4 | 90% | 109.92 | 16,777,216 | 16 |
| [DeepSeek V4.1 Flash 1214 · headless](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/tree/b08c3201e943558f85cfce5b90d933b53051b542) | 1 | 95% | 121.41 | 1,048,576 | 4 |
| [DeepSeek V4 Flash 0731](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-One-DGX-Spark/tree/fdcd538fbf95fb15b2d6850db9613d22b2c889b8) | 1 | 94% | 115.15 | 439,622 | 1 |
| [GLM-5.3-Flash](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark/tree/ccfc2be6681f76d3dcd9bc1e83865cccc8ec5a00) | 1 | 95% | 121.04 | 805,888 | 4 |
| [GLM-5.3-Flash](https://github.com/MiaAI-Lab/GLM-5.3-Flash-1210-DGX-Spark/tree/ccfc2be6681f76d3dcd9bc1e83865cccc8ec5a00) | 2 | 90% | 99.77 | 4,196,352 | 4 |
| [Inkling 2 Small](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/tree/5afbcadbda186aba19dd33fb565f8b96330102de) | 2 | 90% | 113.12 | 1,048,576 | 4 |
| [GLM-5.3](https://github.com/MiaAI-Lab/GLM-5.3-EXL3-3x-DGX-Sparks-TensorFold/tree/eb6414b488c3bc58605cad3dc96391c7584d6bec) | 3 | 90% | 113.92 | 499,712 | 1 |
| [Amazon Ergo](https://github.com/MiaAI-Lab/Ergo-1.1T-DGX-Sparks/tree/db871cc7ffa80b333e8d105a9df3a85ccb217b90) | 4 | 90% | 112.33 | 2,097,152 | 4 |

Both paired DeepSeek V4.1 recipes require NVMe-backed Engram tables and a
direct dual-rail link. One-Spark 1214 also requires a dedicated headless
machine, display memory reclamation and a tuned kernel. Check actual free
memory before changing the cap. The 0731 launcher fixes utilization at 94%
and its cache can vary between boots. Inkling assumes balanced sharding.
Ergo reserves four fixed slots. These estimates give no draft speedup.

### Compare deployments

Every Spark has one GPU. Choose the cabling available to each independent
replica. **Direct pairs + switch** uses a direct link for each two-Spark
replica and a switch for larger groups. **Direct pairs + rings** gives each
larger group its own ring and excludes mixed TP/PP layouts. **Switch only**
excludes recipes that require a direct pair. **Direct pairs only** limits a
copy to two machines. [NVIDIA documents two ports per Spark](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html),
each up to 200 Gb/s. The estimate uses one directional link per hop and
then applies bandwidth efficiency. It gives no extra speed for a second
rail and excludes congestion, switch contention and MoE dispatch traffic.
Older exports with virtual multi-GPU Sparks or faster links import as one
GB10 per host with a maximum of 200 Gb/s per link.

Expand **Compare deployments** and enter a decode speed and a minimum number
of simultaneous users for each generation model. The search includes staged
models and leaves other workloads in place. It checks memory, runtime, prompt
and layout constraints before ranking complete splits. Changing the recipe
in this panel previews it until **Apply**. The planner keeps the existing
memory cap, cache settings and pool size. Idle Sparks still incur pool cost.

- **Interactive** maximizes simultaneous users after meeting each minimum.
- **Peak throughput** sums individual decode peaks at separately sampled
  loads up to 128 users per model. The peaks may occur at different loads.
- **Fewest Sparks** minimizes assigned machines while meeting each minimum.
- **Redundancy** tests each model after losing one complete replica. Every
  model must still meet its minimum. This assumes disjoint machines and
  excludes restart time and common switch failure.

The synchronous search compares all layout choices per count and keeps
the top 16 splits. Its limits are 64 available Sparks and 256 model ×
Spark combinations. The default 10 tok/s is an editable example.
The workload follows the selected prompt and output distributions.

For native TP4 the [launcher settings](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/blob/b338f887fa36a5d562d135f04c4b956a63e9d636/scripts/config.sh)
use the [510.286 GB checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe)
with NVMe-backed Engram, 72.38 GiB rank files and 16 full 1,048,576-token
slots. The [engine memory table](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/blob/b338f887fa36a5d562d135f04c4b956a63e9d636/ds41f-4xgx10-switchless/docs/engine.md)
informs the 890 bytes per global position plus 40 local rings of 256 × 528
bytes per slot, replicated on every rank. The 16 GiB runtime allowance is
a conservative estimate for workspace, graphs, Engram row cache and staging.
Measure actual peak use and leave room for the optional session store.
Throughput excludes NVMe latency, speculative speedup and image processing.

The [single-Spark](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/blob/79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0/README.md)
and [paired](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/blob/deadcf390b3057d7d4b359ba26dc42fb9a071635/README.md)
cards report top-token agreement of 93.43% and 97.13% with the source
weights on 123 held-out 4K conversations using INT8 kernels. The planner
keeps this fidelity measure separate from task quality and routing.
Sources reviewed on 18 December 2026.

## Memory and alternative builds

- Host tables consume physical memory once per copy. Unified-memory systems
  charge them on the GPU that owns each table. On discrete systems the planner
  checks known host limits, including co-located models. When only a total
  is published, tables receive equal shares. Allow additional host workspace.
- [Qwen FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local/blob/3c1a551a78413644741ed0057952b51e4d9df940/README.md) keeps 28.8 GB of tables in host RAM
  on a 96 GB RTX PRO 6000. The resident Spark version includes them in its
  device budget. Both reserve space for unpacked scales.
- [OpenAI Metal](https://github.com/openai/gpt-oss/blob/277020131d524f06bed5f66b694a92ed7f6e5224/README.md#reference-metal-implementation) allocates GPT-OSS 120B cache in FP32.
  Laguna S 2.1 has separate [96.03 GB GGUF](https://huggingface.co/poolside/Laguna-S-2.1-GGUF/blob/19036076775e9ba6758595f78af99cb976ef8ff0/laguna-s-2.1-Q4_K_M.gguf)
  and [99.70 GB NVFP4](https://huggingface.co/poolside/Laguna-S-2.1-NVFP4/blob/826aacdf6d8b2699d4e367def6f17c83b06044c2/README.md) choices. The vLLM option
  uses the 256K serving example and offers the matching DFlash companion.
- [NVIDIA's GLM Flash RTX launcher](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local/blob/76348ddb2be2e35e39ecfc00e75dc07703f4f3d5/README.md) requests 98.5% utilization.
  The [TensorFold RTX build](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-RTX-PRO-6000-TensorFold/tree/61ef814d790a22f942bd030e36f8c38e72fa90b0) repacks weights and adjusts the
  cache at startup. The picker links to both when two 96 GB cards are configured.
  SSD-streamed DeepSeek Pro, Hy4, Qwen and Ergo setups also appear as references.
  These paths have no modeled throughput or automatic placement.
- Bonsai text-only packs omit the optional projector. Image demand requires
  a vision-capable pack. LFM2.5 2.6B supports 131,072 tokens and a separate
  [llama.cpp Q4_K_M build](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/blob/e7caca5d835a3901a8e0d63e94009429bafafdfc/README.md). Older Bolt pins remain importable.

## Speech, decision and embedding models

- MiMo V2.5 ASR includes its 2.592 GB audio tokenizer. Inkling text and ASR
  use the same published NVFP4 tensor sizes. Jais ASR tracks FP8 and AWQ
  error rates separately. The gated Cohere Transcribe 03-2026 configuration
  still uses estimated architecture details.
- [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/536b17a41bef62d2a67a40ed3df61df26a4389fe/docs/salm/configuration.md#gpu-memory) IQ4_NL and the F16 encoder total 22.023 GB.
  The default 24 GB card budget is 21.6 GB before runtime. CPU-offload settings
  for smaller cards are informational. Host capacity and CPU speed need measurement.
- Mapika and d3 use the released conversions and loader constraints. Intern-Decision
  permits at most 16 questions and 62 choices. [Nemotron 3 Embed 1B](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-NVFP4/blob/14da0654050f2f01f2b8f93ac580e3972cf9d83a/README.md)
  surfaces the publisher's version-specific vLLM warnings.

The catalog checks exercise planner decisions. Actual peak memory, interconnect
performance, storage latency, model quality and throughput require measurements
on the selected system.
