# Maintaining the planner

## Trace a planner edit

A browser tab has a process-local primary state and an optional comparison.
The request middleware locks the scope and leases it through teardown. Keep
`WEB_CONCURRENCY=1`. A stateless agent calculation reconstructs its own inputs.

For an artifact edit, follow `web/planner.py` → `planner_service.change_artifact`
→ `domain.hardware.set_model_artifact` → `engine.placement.strategies.retune_model`.
Check runtime and cache choices before writing an assignment. A bulk add stages
all assignments before publishing any. Scenario imports reconstruct pools,
map saved GPU IDs, restore assignments and settings, then normalize and retune.
The serializer writes version 2 and accepts both versions 1 and 2 on import.

Top-level settings invalidate derived values through `PlannerState.__setattr__`.
Use `domain.revisions.bumps_revision` for nested edits and `touch()` for engine
edits that change nested objects directly. Extend the mutation inventory and
the browser or service test for each new edit.

## Add a model or workload

1. Define the immutable model in its family. Give derived models their own key.
   Register family-local checkpoint defaults in `CHECKPOINTS` and additional
   same-precision artifacts in `ARTIFACTS`. Include new families in the
   explicit assembly in `data/models.py`. Check picker order, source records,
   archived keys and migration safety. The November overlay lists its intended
   replacements explicitly.
2. Keep checkpoint bytes, resident weights, active traffic, execution support
   and KV/recurrent formats independent. Check the per-GPU bottleneck at the
   heaviest pipeline stage and preserve data-parallel replication.
3. Use `evaluate_deployment` for physical fit and `assignment_issue` for the
   selected workload. A chart sweep and a specific project can probe a different
   request length. A single failure at the portfolio mean must not erase valid
   points at other lengths. Keep unsupported execution explicit.
4. Implement native work in `engine/inference/`. Carry the unit through
   selection, capacity, allocation, cards, reports and charts. The frontier
   optimizes independent alternatives at a speed floor. Benchmark screening
   produces hypotheses for research. Neither output is a measured benchmark.
5. For a new mode, register its label, workload, panel and identity needs in
   `domain/settings.py`. Add the series and combined A/B dispatch under
   `presentation/`. Both public chart endpoints use the same builder. The
   browser reads panel variants from rendered buttons. Keep shared scripts
   deferred and ordered in `templates/planner_js.html`, and preserve stylesheet
   order in `templates/planner_css.html`. Use Flask asset URLs for each file.

## Allocation and caches

The projection pipeline builds supply, orders demand, allocates hourly capacity,
prices outcomes, calculates impact and summarizes results. PortfolioPolicy and
WorkloadStudy supply the allocator with workload profiles, tariffs, quality and
capacity probes. Interactive work consumes its arrival hours first. Batch work
uses remaining hours. Account for retries in actual consumption and conserve
useful demand separately within each native unit.

| Derived value | Required identity and lifetime |
|---|---|
| Geometry and memory | Immutable model key for geometry, runtime and cache format for bytes, layout and context where applicable |
| Configured model | Catalog object identity, artifact, backend, KV, recurrent and runtime choices |
| Chart response | Scope, A/B content, mode, and assignment IDs for ID-bearing series. ETag hashes response bytes |
| Swap suggestions | Scenario fingerprint, model/pool identities and current pricing revision |
| Study response | Visitor, tab scope, panel, inputs, pricing and progressive stage. Deletion invalidates outstanding work |
| Study memo | Detached numeric inputs and prior allocation state. Keep names and live states out |

A scenario fingerprint is memoized by revision. It removes generated IDs and
plot mode, so consumers must add those separately when they affect the output.
SQLite retention and visitor deletion are independent of session eviction.

## Reproduce checks

Run the repository checks in the README and AGENTS file from the virtual
environment. The normal mypy run follows imports and checks untyped bodies.
Characterization fixtures cover charts, projections and report text. Review
any numerical or wording differences before updating those fixtures.

Run `python benchmark_planner.py --repeats 4` in a fresh process for first-call
and warm median wall time in milliseconds plus output hashes. Compare revisions
on the same idle machine, interpreter and pricing date. Startup measures app
construction after imports. These timings measure the software itself.

With Node, the `playwright` package and its WebKit browser available, run
`PYTHONPATH=. python tests/browser_acceptance.py`. The launcher starts an
ephemeral loopback server and uses a temporary SQLite store and generated
test password. It exercises blank setup, GPU/model selection, artifact
changes, rapid mode switches, comparison, scenario download and reimport,
a narrow picker and authenticated admin navigation. No existing browser
profile or running planner instance is used.
