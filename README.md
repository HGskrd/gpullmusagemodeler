# GPU/LLM Usage Modeler

In **Economic result**, open **Show economics → Alternatives** to compare local coverage and daily costs using the current workload. See the [comparison guide](docs/decision-analysis.md).

The [18 December catalog review](docs/catalog-audit-2026-12-18.md) covers all local
models, hosted routes and archived keys, with examples of how capacity changed.
See the [hosted pricing notes](docs/hosted-api-audit-2026-12-18.md) for dated terms.
The [11 November audit ledger](docs/catalog-audit-2026-11-11.md) records capacity
and billing corrections, five local models, eight hosted choices and exact artifacts.
The [27 October release ledger](docs/model-releases-2026-10-27.md) records the prior
47 model/mode additions, pinned sources, artifact sizes and capacity assumptions.

A Flask web application for planning and modeling multi-model LLM deployments across GPUs and AI accelerators. It lets you configure accelerator pools, LLM workloads, and traffic distributions to project infrastructure costs and throughput.

## Artifacts and execution formats

In **+ Add model**, open **Weights** to compare pinned checkpoints, estimated conversions,
compatible layouts and machine-specific requirements before adding a model. See the
[local deployment notes](docs/local-deployments-2026-12-18.md) for DGX Spark, Mac,
workstation and speech examples. The default memory cap remains 90%.

Model cards select a checkpoint artifact by pinned repository/revision, with separate
choices for serving runtime/version, execution backend, attention KV, and recurrent
state. The picker includes compatibility casts even when they are the same size as,
or larger than, the native release. Unpinned conversions remain explicit estimates.
The API catalog exposes the same artifact IDs, format policies, provenance, and
separate storage/traffic/compute/runtime evidence.

Scenario exports use version 2. Version 1 imports keep their precision, topology,
speculation and legacy calculation/cache assumptions; selecting an artifact opts
into the current model. Version 2 persists `artifact_id`, `execution_backend`,
`serving_runtime`, `runtime_version`, `kv_precision`, and `recurrent_precision`,
while retaining `prec` for compatibility and validating that it matches the artifact.

Checkpoint tensor bytes, GPU-resident weights, host tables and BF16 expansion are
reported separately. Loading footprint is a lower bound; loader workspace and kernel
repacking buffers are unmeasured. Existing non-KV runtime reservations still apply.
Active MoE traffic uses the captured mixed-operator shares (or the existing geometry
override), not the resident checkpoint average. These traffic and throughput values
are estimates. Phase-specific format inventories are not available: different
prefill-active geometry is conservatively charged at BF16. Attention/recurrent work
is charged at BF16 throughput rather than FP4 expert-GEMM peak.

Auto resolves FP4 hardware capability separately from execution. W4A16 retains
compressed weights and charges four-bit operators at BF16 matmul throughput; no
fixed FP4 fallback speedup is asserted. Kernel availability/dequantization overhead
still needs calibration. The [NVIDIA Lightning vLLM recipe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)
(reviewed 2026-10-17, documented vLLM 0.27.1) selects W4A16 on DGX Spark/Hopper/Ampere;
a recorded runtime version is not a validation of that installation. Other runtime
paths are marked estimates, and explicitly unsupported native FP4 choices have no
capacity. Generic recurrent state defaults to conservative FP32 with BF16 convolution
buffers, independent of KV; validate the actual runtime. Architectural fixed mixed
cache layouts remain authoritative. DeepSeek V4 NVFP4 footprints include the converted
scale tensors from all [Flash 0731](https://huggingface.co/nvidia/DeepSeek-V4-Flash-0731-NVFP4/tree/f1caa71142bd0be02f728c79f75042ac1e461579)
and [Pro 0813](https://huggingface.co/nvidia/DeepSeek-V4-Pro-0813-NVFP4/tree/a6ed51e09c9f9ae455c424cc7b83a322d6744485)
shards, excluding file headers. Runtime repacking remains unmeasured.

## Accuracy and Scope

This project is a closed-form capacity estimator, not a request-level simulator. It combines published hardware rooflines and model architecture metadata with explicit efficiency, runtime-memory, batching, topology, prefix-cache, and workload-shape assumptions. Results are most useful for comparing scenarios and identifying capacity constraints; they are not a substitute for benchmarking the exact model, quantization, serving runtime/version (for example vLLM), hardware topology, and service-level objective you intend to deploy.

Model-fit routing and same-hardware swap recommendations use weighted task-quality profiles across coding, reasoning, long-context, multilingual, vision, and general capability. Domain evidence is blended with a weighted geometric mean so one strong axis cannot fully hide a weak required axis. Every missing model/domain pair falls back to the confidence-adjusted global quality score; benchmark names, raw scores, crosswalks, and sources remain explicit because vendor harnesses are not interchangeable.

The [18 December quality review](docs/quality-review-2026-12-18.md) links the 41 previously unscored language models to release evidence or explains why a result was excluded. It also compares seven single-GPU estimates with published measurements of Ternary Bonsai 2.5 27B. These comparisons leave the capacity forecast unchanged.

Before using a result for procurement or financial planning:

1. Review the pre-filled amortized GPU-hour TCO and replace it with your actual quote or internal chargeback rate when available.
2. Match the input/output distributions and interactive-versus-batch mix to the real workload.
3. Calibrate bandwidth efficiency, compute efficiency, non-KV runtime memory, and prefix-cache hit rate against representative serving-runtime measurements.
4. Review model and hardware provenance, confidence, preview status, and context-window limits in the UI.
5. Treat maximum-throughput points separately from latency-constrained interactive capacity.

For vLLM deployments, useful calibration signals include request counts, prompt and generation tokens, KV-cache usage, prefix-cache hits, time to first token, inter-token latency, and request throughput. Use analogous scheduler and cache metrics for other runtimes. Keep a before/after planner report with the benchmark fixture whenever changing a catalog entry or formula.

New scenarios assume 95% reuse of repeated expert selections, 65% of one-way link bandwidth and 50% prefill/decode interference. Adjust these estimates under **Memory & engine → Efficiency parameters**. Older saved scenarios keep their original assumptions. With Speed target enabled, User Pareto estimates sustained output tokens per user per second over repeated requests, including prompt processing, prefix reuse and prefill/decode interference at the mean input and output lengths. With the target disabled it shows decode speed alone. User Pareto compares throughput at the largest shared load and shows how the estimates respond to changes in efficiency and reuse. See the [calibration guide](docs/calibration-benchmark.md) for topology tiers, sensitivity inputs and measurement guidance.

Hybrid/recurrent architectures are modeled with separate token-growing attention KV and fixed recurrent-state traffic. The default decode path conservatively reads and writes recurrent state once per target block; runtime-specific buffering such as ReplaySSM still requires calibration. Kimi K3 prefill capacity also includes a conservative Block AttnRes activation bound. MoE estimates do not yet charge expert-parallel dispatch/combine collectives, and the planner surfaces that omission wherever a MoE model is selected.

Mistral 5 Nano and Flash use a separate [preview runtime profile](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3) reviewed on 2026-12-18. Each forward estimates the distinct experts read across all positions using independent top-10 routing among 512 experts. A prompt projects just its last row into vocabulary logits. Native MTP loads an optional block, seeds its cache during prefill and catches up on the verification window before drafting the next two positions. A three-token proposal reserves four Gated DeltaProduct state slots with extended convolution history. Sparse attention and index storage include FP8 scales. The three residual streams use the profiled non-KV activation budget. Shortcut overlap defaults to zero. Calibrate routing, kernel overlap, acceptance and runtime memory against the intended workload. The [community GB10 port](https://github.com/benjaminpetit/nemochonk-gb10) informs the Nano W4A16 estimate. Flash uses the same unmeasured acceptance assumption.

Decoder prefill charges the causal attention triangle (each prompt query attends only to positions at or before it); bidirectional encoder prefill (embedding models) charges the full rectangle. Absorbed-MLA decode scores the joint latent+rope key, so its per-row attention FLOPs follow the latent geometry rather than `4 × head_dim`. Prefix-cache hits remove prefill compute but not KV residency: capacity is charged at the full prompt length per sequence without simulating prefix sharing across concurrent requests. Decode slot counts are average-occupancy figures under steady-state continuous batching (`input + output/2` resident KV); a fully synchronized cohort peaks at `input + output`. Reported TTFT is the batch-prefill makespan (the last user in the batch), not the mean.

Choose a drafter in **Spec. dec.** and use the neighboring **k Auto** menu to set a fixed draft depth. Expand a model row and open **Compare drafters** for checkpoint details. In User Pareto and User Capacity, Auto compares every feasible depth with Off at each sampled user count. It requires a modeled decode gain of at least 1%. Hover for the choice at that load. Each point assumes its own memory allocation and excludes switching costs. The deployment summary and cost estimates use one operating point, normally 32 users or fewer if capacity is lower. Each verified position reads the sequence KV. Draft prompt work ranges from KV projections to a full prompt pass, depending on the checkpoint. The [December speculative decoding review](docs/speculative-decoding-2026-12-18.md) lists each target, independent draft downloads where available, published acceptance fits, assumptions and exclusions.

DeepSeek V4.1 Flash uses a separate CED/CSA2 path: 8B active prefill plus a bounded 128-token decoder replay, 16B active decode, four shared global KV pools, and eight sparse indexers with a 16,384-position cap for later decoder indexers. The optimized runtime cache uses 288 bytes per main row, 68 per index row, and 528 per FP8 local row including scales. Its 890 B/token global slope excludes the bounded local cache. Global KV is conservatively replicated on each TP rank and PP stage; attention reads are charged for every consuming layer. Prefill uses a conservative final-context attention rectangle and the busiest pipeline stage. The fixed KV layout assumes optimized serving kernels, independent of selected weight precision; reference inference buffers can be larger.

The V4.1 native 510.286 GB checkpoint includes 196B Engram parameters, vision, and DSpark tensors. The generic native deployment keeps 202.758 GB of FP8 Engram tables including scales in system RAM per copy, leaving 307.528 GB of GPU weights. The paired TensorFold EXL3 and four-Spark native DSGB10 recipes use NVMe-backed tables. Use [Compare deployments](docs/local-deployments-2026-12-18.md#compare-deployments) to compare complete Spark allocations, speed targets and replica failure. For RAM-resident Engram and N-gram models, the planner assigns each table once per replica to TP rank zero of its pipeline stage, assuming equal table sizes when only a total is known. On unified-memory devices the tables compete with GPU weights, runtime and KV under the physical memory cap. A smaller GPU allocation limit also applies where specified. Discrete servers check table storage against installed host RAM where known. Allow separately for host runtime, loader workspace and lookup buffers. Transfer latency is unmeasured. Vision-encoder latency and persistent SSD cache are outside the estimate. The optional DSpark calculation uses an unmeasured acceptance prior. Placement corrected 2026-09-29 using [the inference description](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2) and [vLLM CPU-offload recipes](https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml). Native active compute/traffic uses exact routed-expert geometry with remaining operators conservatively charged as BF16. Quality and verbosity retain a low-confidence V4 Flash family proxy pending comparable evidence. Sources captured 2026-09-10: [official report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/df42c109f1defefcbfcedbe7d905718a12266e40/DeepSeek_V41_Tech_Report.pdf) and config/index at the same revision.

Cloud entries may define an input-length threshold and a second set of long-context input, cached-input, and output rates. Tier selection honors each provider's inclusive or exclusive threshold. Context/output eligibility uses actual generated tokens after the verbosity assumption; cost comparisons retain useful-work units. Explicit billing profiles can select cache-write TTL, service tier, region and pricing date. Cache writes consume the remaining input token budget after cache reads. Ordinary input, reads and writes use separate rates. Token discounts and storage charges are independent. Default quotes use currently effective catalog rates. Date-only price changes use midnight UTC, and published intraday boundaries use the provider's offset. The [December hosted API audit](docs/hosted-api-audit-2026-12-18.md) details request-size routing, cache billing, overrides and remaining approximations.

To export hardware/model combinations for a web-search agent, see the
[benchmark research queue](docs/benchmark-research.md). The offline CLI generates
JSONL tasks with calculator-screened configurations, source context, deterministic
sharding, and resumable completion IDs. A bounded exploratory queue samples rejected pairs.

Kimi K3.1 Pro is a separate catalog entry from K3. The [official release config and card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/6d0a0202956796543364d666ab19c6ad1a494ee1)
retain 69 KDA layers and replace the 24 dense MLA layers with gated DSA
(32 × 128 index heads, top-k 2,048). The native MXFP4 checkpoint occupies exactly
1,561,217,377,280 bytes across 96 shards. Main KV still grows with the full context;
decode reads selected latents plus a full-context index scan. The
[vLLM release description](https://vllm.ai/blog/2026-11-04-kimi-k31-pro)
supplies the 132-byte FP8 index key and 576-element MLA cache layout. Index keys
stay FP8 independently of the main cache choice. Optional MXFP4 index keys, DCP,
fused-kernel gains, cache-page padding and vision latency are not simulated.
The separate DSpark preview uses a GSM8K-specific acceptance fit; transfer to
other workloads needs calibration. Quality and token efficiency are uncalibrated
placeholders. Sources captured 2026-11-04; estimates are not runtime benchmarks.

## Requirements

- Python 3.10+
- Docker and Docker Compose, for container deployment

By default the app listens on `0.0.0.0:5014`, so it is reachable from the local network or from a VPS public interface when firewall rules allow it.

## Docker Deployment

1. **Clone the repository**

   ```bash
   git clone https://github.com/HGskrd/gpullmusagemodeler.git
   cd gpullmusagemodeler
   ```

2. **Create an environment file**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` before deploying. Set a strong `PLANNER_SECRET_KEY`, and set `PLANNER_ADMIN_PASSWORD` if you want to enable `/admin`.
   For an internet-facing deployment, terminate TLS at a reverse proxy and set `PLANNER_SECURE_COOKIES=true` and `PLANNER_BEHIND_PROXY=true`. Only enable `PLANNER_BEHIND_PROXY` when the proxy sets/overwrites `X-Forwarded-For` itself; if clients can inject that header, they can spoof IPs to evade the per-IP rate limits.

3. **Start the app**

   ```bash
   docker compose up --build -d
   ```

   The app will be available at `http://<server-ip>:5014`.

4. **View logs or stop the app**

   ```bash
   docker compose logs -f
   docker compose down
   ```

The Compose setup stores planner snapshots in the named Docker volume `gpullmusagemodeler_planner-instance`, mounted at `/app/instance` inside the container.

The interactive planner state is currently held in process memory. Keep `WEB_CONCURRENCY=1` in production and use `GUNICORN_THREADS` for request concurrency. The shipped Docker command refuses a `WEB_CONCURRENCY` value other than `1`, because separate worker processes do not share memory and would make a browser session appear to swap between different planner states. `compose.yaml` pins it to `1`. If you use a different WSGI command or process manager, you must likewise configure exactly one process.

### Manual Docker Run

```bash
docker build -t gpullmusagemodeler .
docker run -d \
  --name gpullmusagemodeler \
  --restart unless-stopped \
  --env-file .env \
  -p 5014:5014 \
  -v gpullmusagemodeler-instance:/app/instance \
  gpullmusagemodeler
```

## Non-Docker Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/HGskrd/gpullmusagemodeler.git
   cd gpullmusagemodeler
   ```

2. **Create and activate a virtual environment**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set your values (see `.env.example` for the required variables).

5. **Run the app**

   ```bash
   python app.py
   ```

   The app will be available at `http://localhost:5014` and `http://<your-lan-ip>:5014`.

To change the bind address or port, edit `.env`:

```bash
HOST=0.0.0.0
PORT=5014
```

For local debugging, add `DEBUG=1` or `FLASK_DEBUG=1`.

## Agent API

LLM agents can use the calculator without a browser session through the stateless
`POST /api/v1/calculate` endpoint. It accepts the existing scenario export format
inside a `scenario` field and returns normalized A/B configurations, structured
capacity/economics estimates, fit diagnostics, and optional text reports/charts.
API calls do not save snapshots, set cookies, or change browser scenarios; each call
logs one usage event (endpoint, status, requested model/GPU keys) under a pseudonymous,
daily-rotating id so `/admin` can show what agents ask.

Use-case definitions accept `workload_kind`: `llm` (the legacy default), `asr`,
`embedding`, or `decision`. Native stages route only to their matching model family;
text API prices are not used as native cloud fallback. Six presets cover recorded
transcription, live captions, corpus indexing, query embeddings, ticket routing, and
content moderation. Pair these independent stages with the related LLM presets and
align their volumes; pipeline dependencies and end-to-end latency are not simulated.

Native estimates cover capacity, not task accuracy or retries. LLM difficulty/SLO
and prefix reuse do not apply. ASR accounting units are audio seconds (3600 per
recorded hour); WTP is per million audio seconds. ASR batch work conservatively uses
realtime stream capacity without faster-than-realtime credit. Embedding and decision
units are formatted input tokens. Decision workloads select Choose, Decide, Score,
or Extract spans, with questions/fields per document and options/score levels. Legacy
scenarios default to Choose with one question and four options. Decide uses two
outcomes. Tokens/unit must include the document and formatted schema; document
volume is the scale value. Supported tasks are explicit checkpoint capabilities;
unsupported tasks receive no capacity or text-cloud fallback. Flash v1.2 supports
Choose/Decide/Score (official model card checked 2026-11-18); Decider Flash v1.3 adds span extraction through Locate, with its FP32 adapter/head
kept resident and a conservative dense span-score scratch estimate. This is an
uncalibrated capacity proxy, not an extraction benchmark. Existing profiles
control shared versus per-question forward passes. No generated output is charged.
Mixed primitive requests are represented as separate workloads; shared compute
across those workloads is not credited. Historical `tokens_day` report fields retain these
accounting units for compatibility, with explicit native `workload_kind`,
`workload_unit`, and `quality_status` on project results. Mixed-modality totals are
accounting aggregates, not comparable task counts. Source links and scenario
assumptions appear in the use-case library (native sources checked 2026-10-24).

Start at [`/llms.txt`](llms.txt) or read the [API guide](docs/api.md). Runtime
discovery is available at `/api/v1/catalog`, `/api/v1/example` and
`/api/v1/openapi.json`. No API key or cookies are required; existing request-size
and per-IP rate limits apply.

```bash
curl --fail-with-body http://localhost:5014/api/v1/example -o request.json
curl --fail-with-body http://localhost:5014/api/v1/calculate \
  -H 'Content-Type: application/json' --data-binary @request.json
```

## Environment Variables

| Variable | Description |
|---|---|
| `HOST` | Bind address for `python app.py`; defaults to `0.0.0.0` |
| `PORT` | HTTP port; defaults to `5014` |
| `PLANNER_ADMIN_PASSWORD` | Password for the admin interface |
| `PLANNER_SECRET_KEY` | Flask session signing key; set this to a strong random value before deployment |
| `WEB_CONCURRENCY` | Gunicorn worker count used by the shipped Docker command; must stay at `1` while planner state is in process memory |
| `GUNICORN_THREADS` | Gunicorn thread count; defaults to `4` |
| `GUNICORN_TIMEOUT` | Gunicorn request timeout in seconds; defaults to `120` |
| `PLANNER_TRACKING_ENABLED` | Persist planner scenario snapshots and visitor analytics; defaults to `true` |
| `PLANNER_SNAPSHOT_RETENTION_DAYS` | Delete snapshots, analytics events and idle visitor rows older than this many days; defaults to `90`; `0` keeps the full history indefinitely |
| `PLANNER_SNAPSHOT_MAX_PER_TAB` | Maximum snapshots retained per browser tab; defaults to `250`; `0` keeps every snapshot |
| `PLANNER_ADMIN_PAGE_SIZE` | Snapshots rendered per admin page; defaults to `100` |
| `PLANNER_STATE_TTL_SECONDS` | Idle lifetime for an in-memory planner scope; defaults to `86400` |
| `PLANNER_STATE_MAX_SCOPES` | Maximum active in-memory browser scopes; defaults to `5000` |
| `PLANNER_MAX_TABS_PER_VISITOR` | Maximum active tab scopes accepted per visitor; defaults to `64` |
| `PLANNER_CHART_CACHE_MAX_SCOPES` | Maximum browser scopes with cached chart JSON; defaults to `5000` |
| `PLANNER_SWAP_CACHE_MAX_ENTRIES` | Maximum cached model-swap recommendation results; defaults to `256` |
| `PLANNER_MAX_IMPORT_BYTES` | Maximum scenario/use-case JSON import size; defaults to `1048576` |
| `PLANNER_MAX_REQUEST_BYTES` | Maximum total HTTP request size; defaults to `2097152` |
| `PLANNER_RATE_LIMIT_PER_MINUTE` | Per-IP mutation-request limit; defaults to `600` |
| `PLANNER_RATE_LIMIT_MAX_IDENTITIES` | Maximum source addresses tracked for rate limiting; defaults to `20000`. Expired windows are swept first; if the map is still over the cap the least recently active entries are dropped |
| `PLANNER_ADMIN_LOGIN_ATTEMPTS_PER_MINUTE` | Per-IP admin login attempt limit; defaults to `10` |
| `PLANNER_SECURE_COOKIES` | Require HTTPS-only session and visitor cookies; enable behind an HTTPS reverse proxy |
| `PLANNER_BEHIND_PROXY` | Trust `X-Forwarded-For` and `X-Forwarded-Proto` from exactly one reverse-proxy hop; defaults to `false`. Only enable when the proxy overwrites these headers, otherwise clients can spoof IPs to evade rate limits |
| `PLANNER_CLOUD_POLICY` | Optional path to a JSON policy that restricts corporate-cloud models, adds gateway presets, and overrides negotiated input/output prices; invalid policies fail at startup |
| `DEBUG` / `FLASK_DEBUG` | Enable Flask debug mode for local development |

### Corporate Cloud Policy

Set `PLANNER_CLOUD_POLICY` to a JSON file when procurement exposes only part of the public cloud catalog or negotiated prices differ from catalog prices. All sections are optional; model keys must already exist in the `data` package.

```json
{
  "allowed_models": ["gemini-flash-lite", "gemini-pro"],
  "price_overrides": {
    "gemini-pro": {
      "in_per_m": 1.0,
      "cached_in_per_m": 0.1,
      "out_per_m": 8.0
    }
  },
  "corpo_presets": {
    "negotiated": {
      "label": "Negotiated gateway",
      "models": ["gemini-flash-lite", "gemini-pro"]
    }
  }
}
```

The policy is validated and loaded once at startup. Unknown models, invalid prices, malformed sections, or custom presets outside the allowlist stop startup with a clear error. Restart the app after changing the file.

## Response Compression and Security Headers

HTML, JSON, and HTMX responses over 1 KB are gzipped when the client advertises
`Accept-Encoding: gzip`. Static assets are compressed separately and cached in
memory keyed by file mtime and size, because Flask serves them in passthrough
mode that the response-level compressor cannot touch. Compressed static
responses carry a `-gzip`-suffixed ETag so a shared cache keeps the encoded and
identity variants apart; revalidation of either variant still returns `304`.

Every response carries `Content-Security-Policy`, `X-Content-Type-Options`,
`Referrer-Policy`, and `X-Frame-Options`. The policy resolves all fetchable
content to `'self'` — no template references an external origin — while keeping
`'unsafe-inline'` for scripts and styles, which the templates still rely on.
Tighten those two directives if you remove the inline script block in
`templates/base.html` and the inline `style` attributes.

## Scenario Data and Privacy

The planner stores complete A/B scenario snapshots—including hardware, model assignments, topology, costs, workload shapes, and use-case economics—so administrators can inspect how planning decisions evolve. Snapshot persistence is enabled by default, bounded to 90 days and 250 snapshots per browser tab; set either limit to `0` for unlimited history. Stored rows omit use-case definitions that match the built-in presets and reattach them on read, so custom libraries are preserved without duplicating preset content in every row.

Snapshots are stored transactionally in `instance/planner_snapshots.sqlite3`; the legacy JSON file is imported on first use when present.

The same database holds visitor analytics for the `/admin` insight pages (overview, audience & geography, personas, people, journeys & friction, demand & gaps; the raw snapshot browser moved to `/admin/snapshots`). Each visitor row keeps first-touch context only: Cloudflare's `CF-IPCountry` and, when the **Add visitor location headers** managed transform is enabled, `CF-IPCity`/`CF-Region`/`CF-Timezone`; the referrer *host*; `utm_*` tags; the entry path; a device class derived from the User-Agent; and the first `Accept-Language` tag. Per action it stores a slim event (whitelisted form fields plus a compact summary of the affected panel, including whether each model fits); rapid repeats of the same edit collapse into one event. No IP address is stored; cookie-less agent-API callers are grouped by a salted hash that rotates daily. Indexing crawlers are not recorded, and browsers that log in to `/admin` are flagged internal and hidden by default. Personas on the admin pages are transparent rules over these events (`static/admin/admin.js`), not stored labels. The calculator discloses this behavior and provides a **Delete my scenarios** action that removes the current visitor's persisted snapshots, analytics events and visitor row, and in-memory state. Set `PLANNER_TRACKING_ENABLED=false` when a deployment should not retain scenarios, or configure the optional retention limits above.

Complete scenarios can be exported and imported as versioned JSON from the calculator. Treat these files as potentially sensitive infrastructure-planning data.

## Module Layout

`app.py` builds the Flask application. The dependency tests inspect individual
modules, including relative imports, and require every application module to
belong to a layer. No upward import exemptions are needed.

| Layer | Modules | Responsibility |
|---|---|---|
| Catalog | `data/`, `cloud_policy.py`, `use_case_evidence.py` | Architecture, artifacts, devices, pricing, quality and evidence |
| Domain | `domain/`, `scenarios.py` | Planner state, assignments, projects, settings, revision tracking and versioned scenario codecs |
| Infrastructure | `infrastructure/`, `tracking.py` | SQLite schema and migration, snapshot encoding, visitor analytics, bounded caches |
| Engine | `engine/inference/`, `deployment.py`, `engine/placement/` | Execution, memory, latency, throughput, topology, deployment evaluation and selection |
| Engine | `engine/market/`, `engine/planning.py`, `engine/workloads.py`, `engine/evidence.py` | Hourly allocation, pricing, projection, recommendations and detached studies |
| Application | `application/`, `planner_service.py` | Validate edits, coordinate retuning, load defaults and restore scenarios |
| Presentation | `presentation/` | Cards, reports, series, chart payloads, machine maps and comparisons |
| HTTP | `web/` | Browser and agent endpoints, session scope, response caches, analytics collection and middleware |
| Browser | `templates/`, `static/planner/`, `static/app.js` | Versioned assets, chart requests, renderers, pickers, import/export and HTMX lifecycle |

The legacy Python entry points `calc`, `state`, `placement`, `engine.economics`
and `presentation.charts` re-export existing callables. Application modules
import their owners directly. See [the maintenance guide](docs/architecture.md)
for extension points, cache identity and regression checks.

## Development and Validation

Run the full regression suite and source compilation checks before changing planner math or catalog data:

```bash
python -m compileall -q app.py application benchmark_feasibility.py benchmark_planner.py benchmark_research.py calc.py cloud_policy.py data deployment.py domain engine infrastructure placement.py planner_service.py presentation scenarios.py state.py tracking.py use_case_evidence.py web
python -m pytest -q
```

Planner-math changes should include numerical invariants for units, global versus per-replica totals, memory accounting, context limits, and latency semantics. Web changes should include route tests for validation, state isolation, authentication, persistence, and retention. The GitHub Actions workflow runs these checks on Python 3.10 and 3.12.
