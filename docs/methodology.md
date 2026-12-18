# What the estimates model

These notes used to sit at the bottom of the calculator page. They describe
what the technical estimates (step 3) include, and how to check them against a
real deployment. For the measurement plan, see
[calibration-benchmark.md](calibration-benchmark.md).

## Model scope

- Roofline estimates, with a continuous-batching approximation.
- Separate prefill, decode and embedding-encoder views.
- KV capacity is anchored to the requested per-accelerator memory, minus
  weights, minus the profiled non-KV runtime memory.
- MoE models use activated parameters for compute and estimate how many
  distinct experts a batch reads. Expert imbalance is adjustable.
- Reused prompt tokens remain visible to new queries and occupy cache.
  A fully cached nonempty prompt still needs a logits pass.
- Local and hosted eligibility use generated length after output expansion.
  Cache occupancy during decode varies with sequence progress.
- A single embedding or decision request traverses every pipeline stage.
  Independent requests can overlap stages at sustained load.
- An explicit prefill/decode interference blend.
- Paged-KV runtime overhead and residual KV slack are modelled.
- A warning when tensor parallelism crosses nodes.
- Decision models: response time against load comes from a queue model
  (M/D/c, Erlang C halved), built from the estimated capacity and the time
  one request takes alone. It is not measured.

The [December catalog review](catalog-audit-2026-12-18.md) describes the
checkpoint evidence, runtime assumptions and representative calculations.

## Calibration

For vLLM deployments, what the model misses shows up in runtime metrics:
running requests, KV-cache usage, prefix-cache hits, prompt tokens and
generation tokens. Async scheduling and CUDA-graph capture sizing also move
real latency and throughput. For other runtimes, use the equivalent scheduler
and cache metrics.

In practice, fit the planner's knobs against representative measurements
rather than refining the closed-form model in isolation.
