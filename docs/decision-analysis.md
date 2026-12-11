# Comparing alternatives

In Step 4, open **Show economics → Alternatives**. Each visible panel
uses its own hardware, models, use cases, pricing and cloud settings. The
comparison uses full modeled capacity and ranks by mean local coverage.
The first row shows your setup. A tick marks that baseline on every bar.
Green shows extra coverage and amber shows coverage lost. Expand an option
to see the assignments, costs and any workloads losing local service.
Open **Current workload breakdown** to inspect individual use cases.

The server calculates the bundled A and B comparisons once at startup and
includes the ranked rows in matching pages. Exports use the active tab’s IDs.
After changes, the browser starts preparing results after 500 ms without
another update, unless the tab is hidden or data saving is enabled. Opening
Alternatives early can show a preliminary pair while the remaining options
are evaluated. Only the complete comparison marks a winner and enables exports.

Search uses a detached snapshot. Duplicate and incompatible assignments are
screened before detailed simulation. The worker reuses request-size timings
and workload results when the inputs and remaining hourly capacity match.
A bounded 16 MiB response cache separates visitors, tabs, panels, settings,
scenario contents and prices. Restarting the process clears these caches.

The controls for calibration, pipeline connections, ownership scenarios,
burst traces, alternative objectives, budgets and timing limits are available
through POST `/econ/study` and saved study files. The calculator does not
require these inputs. Examples below describe these optional settings.

## Reading the results

- The quick view reports local volume divided by total volume within each
  unit. Its reference supply is still a portfolio average. If that shape
  cannot run, supply falls back to the first qualifying runnable project
  shape. Routing always checks the individual project.
- A study crosses nonempty input and output preset buckets, assuming
  independent request lengths. For request probability p and length L,
  its share of a token budget is pL divided by the sum of pL. Each bucket
  gets its own context check, cloud tariff, batch sweep and local service
  cost. A request over context cannot borrow capacity from shorter ones.
  Decode verbosity and retries scale traffic after the shape probe.
- The headline is the arithmetic mean of local volume shares for active
  projects. A small project counts as much as a large one. Inspect local
  request share and volume separately. Audio uses seconds. Embedding and
  decision models use formatted input tokens. Native accuracy is unknown.
- The peak is the highest sampled throughput. The target rate uses the
  fastest sampled batch meeting the text first-token and generation limits.
  The operating rate multiplies that rate, or a matched measured rate,
  by the usable share. First-token time uses prefill makespan. Response time
  adds output length times decode step time. Neither includes queue delay.
  Native capacity uses the same reserve with modality-specific limits.
- Interactive traffic books its own hour. Batch work takes remaining time.
  Within a project the traversal is ascending input length then output
  length, which can favor small requests at saturation. This is a feasible
  scheduling heuristic. It does not estimate an unbiased FIFO response SLA.
- The quality gap is the best capability-compatible local quality minus the
  project's floor, before the success-rate and memory gates. Use evaluated
  quality in [0,1] keyed by project ID/model key. Sensitivity shifts local
  scores only. These scenarios are not statistical confidence intervals.

## Comparing plans

An API study may set `goal`, `gpu` and `count` for alternative hardware.
Candidate generation starts from the current assignments and the planner's
balanced, coverage and quality selections on each candidate fleet. It also
tests retuning, coordinated precision changes for eligible text deployments,
preserved models on replacement hardware when the allocation fits, and a
purchase increment for each of the first four slots. Existing-fleet mode
excludes purchases. Whole-machine increments still apply. The selected API
gateway and workload scheduling rules apply across candidates.

A zero coverage floor preserves current mean coverage for objectives other
than coverage and existing-fleet search. A positive budget rejects unknown
costs. Quality and latency objectives use served text requests only. Look
at workloads losing service in each candidate before making a decision.
Frontier points have no eligible alternative at least as good in cost and
coverage and strictly better in one. This bounded search cannot certify a
global optimum or guarantee resilience. Disable cloud fallback to prohibit
cloud routing. Region eligibility follows the configured cloud policy.

**Export this setup** downloads one calculator panel as a scenario. Import
it to examine assignments. To preserve study-only controls, pipeline,
calibration, original results and assumptions, use **Save comparison**. **Open saved**
recalculates the saved input on the current catalog and shows the previous
and current cost and coverage, plus revision changes. The next ordinary run
uses the live calculator. The standard A/B export also includes a quick
result snapshot with engine, catalog and pricing fingerprints and UTC time.
Replaying an archive cannot restore obsolete runtime binaries or weights.

## Accounting

Local expenditure uses the configured all-in hourly costs unless ownership
is selected. In ownership mode, purchase quotes are allocated per physical
device, including the appropriate share of complete systems. Extra hosts
and networking are a fleet total. The spare fraction increases capital and
idle power and confers no extra serving capacity. Annual support and simple
financing are fractions of initial capital. Straight-line depreciation is
net of residual value. Daily energy uses 24 hours of idle-to-TDP interpolation
by booked time, adjusted for headroom and PUE. Host power is excluded.
Unknown prices or power inputs prevent a complete ownership estimate.

Cloud expenditure is the estimated bill for external work. Avoided spend
prices locally served work against the selected gateway even when fallback
is off. A missing reference makes savings partial and suppresses payback.
Local business value and unserved opportunity use willingness to pay. These
are separate from cash expenditure. The API multiplier reprices results
after routing. Ownership and rental comparisons also leave routing tariffs
unchanged. Simple payback divides capital by avoided daily spend less running
costs. Break-even scales active energy and avoided API cost linearly within
the current load, keeping idle and capital costs fixed. It assumes the same
workload mix. Re-run demand scenarios to test saturation.

## Pipelines and bursts

For a custom study, add each stage as a normal workload. Set `chain` to an
ordered list such as `[{"uid":1},{"uid":2,"ratio":4}]` with the project IDs
from the exported scenario.
For example, use audio seconds for transcription, 4 summary workload tokens
per completed audio second, then 0.2 indexing input tokens per completed
summary workload token. These ratios are examples. Supply observed ratios
for the actual pipeline. Completed work includes local and cloud completions.
Linked stages run first in order, consume the same deployment time as other
work and replace downstream baseline volumes. The model propagates daily
volumes, without propagating exact timestamps or simulating correlated
failures. Each downstream project retains its own day shape.

Burst experiments use the admitted text traffic mix, fixed seed 42, ten
minutes and one-second service steps. The first ten seconds of every minute
receive the burst multiplier, and the rest are reduced to preserve the mean
before jitter. One trace isolates the most frequently served shape. The
mixed trace uses the busiest text deployment, with interactive priority
and batch deferral. It reports service seconds and the 95th percentile of
sampled backlog delay. These are fluid approximations. Batching, prefix hits
and KV limits enter through the service rates. There is no event-level
scheduler, cache eviction model or measured tail-latency guarantee.

## Calibration

Choose **Cost and assumptions → Export probe definitions** for actual operating points. Match hardware,
topology, checkpoint, precision, backend, cache settings, prefix reuse,
batch and lengths. Run a separately provisioned runtime after warm-up.
Use the [benchmark specification](calibration-benchmark.md) for experiments
and recording methodology. Save one record per line in a JSONL file.
This illustrative record uses synthetic counters.

```json
{"id":"replace-with-probe-id","run":"trial-1","runtime":"exact runtime revision","driver":"driver revision","checkpoint":"checkpoint revision","duration_s":60,"completed":150,"holdout":false}
```

Optional numeric fields include resident_gb, kv_gb, ttft_ms, itl_ms,
prefill_tps, decode_tps, concurrency and power_w. Score the observations
from the repository root with the project environment active.

```sh
python -m engine.evidence planner-probes.json measured.jsonl > calibration.json
```

Pass the output’s `records` array as `records` in the study request. Use distinct run IDs and one software and checkpoint revision
per probe. Reserve independent runs with holdout set to true. Median
absolute relative error is reported before and after fitting. With at least
three training observations, their median replaces the target throughput
for that probe only. Observed min and max are a sample range. The user must
verify compatibility with the actual runtime and review holdout error.
No fitted rate transfers across unmatched probes. Latency, memory, other
models and quality remain estimates. Records travel with saved studies.

The scoped POST /econ/study endpoint accepts JSON. To reproduce the live
comparison, send `{"panel":"A","search":true,"util":1}`. The response’s
`result` object can be opened as a saved comparison.
Use the normal tab header. The optional archive field holds a single
scenario. Detailed studies allow 1,000 project/model pairs, 32 linked
stages and 2,000 measurements within request size limits.
