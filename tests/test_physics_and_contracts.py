"""Universal numerical physics, fit-consistency, conservation, and route-fuzz guardrails.

Tests structural invariants across representative models of every architecture
archetype (dense, MoE, MLA/sparse, hybrid linear/sliding, host-offloaded,
speculative, ASR, embedding, decision), multi-vendor GPUs, economics, caching,
scenario roundtrips, and mutation routes.
"""

from __future__ import annotations

import copy
import json
import math
import uuid
from dataclasses import replace

import pytest
from app_factory import create_test_app

import web.session_store as session_store
from calc import _pp_boundary_counts
from data import DIST_PRESETS, GPUS, MODELS
from domain.assignments import GpuPool
from domain.configuration import PlannerState
from domain.project import Project
from domain.projects import normalize_projects
from engine.economics import compute_revenue_projection
from engine.inference.decode import compute_decode
from engine.inference.geometry import per_replica_recurrent_state_bytes
from engine.inference.overheads import _active_weight_bytes
from engine.inference.prefill import compute_prefill
from engine.placement.resolution import evaluate_deployment, resolve_deployment
from planner_service import (
    add_model,
    create_default_state,
    deserialize_scenario,
    set_model_spec,
)
from presentation.charts import chart_processing_pareto, chart_user_pareto
from presentation.model_cards import get_model_info
from presentation.model_picker import panel_quality_floor, picker_row
from presentation.placement_view import _machines
from scenarios import serialize_scenario
from web.cache import scenario_fingerprint
from web.middleware import VISITOR_COOKIE

_ARCHETYPES = [
    ("l8", "H100", 4, "bf16"),  # dense GQA LLM
    ("q35", "H100", 8, "bf16"),  # MoE LLM
    ("deepseek-v4-flash", "H100", 8, "fp8"),  # compressed/sparse MLA + MoE
    ("qwen4-35b-a3b", "H100", 4, "bf16"),  # hybrid linear + sparse + host PLE
    ("g31", "H100", 4, "bf16"),  # dense + local/global sliding window + MTP
]


# ---------------------------------------------------------------------------
# 1. Decode physics: tps == users / lat, monotone per-user speed, finite bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_key,gpu_key,gpus,prec", _ARCHETYPES)
@pytest.mark.parametrize("layout", [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)])
def test_decode_physics_identity_and_per_user_monotonicity(
    model_key: str, gpu_key: str, gpus: int, prec: str, layout: tuple[int, int, int]
):
    tp, pp, dp = layout
    if tp * pp * dp > gpus:
        return
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    state = PlannerState()
    in_dist = DIST_PRESETS["Chat"]["in"]
    out_dist = DIST_PRESETS["Chat"]["out"]

    prev_per_user = float("inf")
    for users in (1, 4, 16, 64):
        result = compute_decode(
            model,
            tp,
            pp,
            users,
            dp,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            in_dist,
            out_dist,
            state.decode_efficiency,
        )
        if result is None:
            continue
        assert result.tps > 0 and math.isfinite(result.tps)
        assert result.lat > 0 and math.isfinite(result.lat)
        # Core identity: aggregate tok/s == users / (inter-token latency in seconds).
        expected_tps = 1000.0 * users / result.lat
        assert result.tps == pytest.approx(expected_tps, rel=1e-2, abs=1.0), (
            model_key,
            layout,
            users,
        )
        per_user = result.per_user_tps
        # Adding concurrent users must never make each individual user faster.
        assert per_user <= prev_per_user * (1.0 + 1e-9), (
            f"per-user speed rose with concurrency for {model_key} {layout} at users={users}: "
            f"{per_user:.3f} > {prev_per_user:.3f}"
        )
        prev_per_user = per_user


# ---------------------------------------------------------------------------
# 2. Prefill & prefix-cache residency bounds + strict context rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_key,gpu_key,gpus,prec", _ARCHETYPES)
def test_prefix_cache_never_inflates_residency_and_overlength_rejects(
    model_key: str, gpu_key: str, gpus: int, prec: str
):
    model = MODELS[model_key]
    gpu = GPUS[gpu_key]
    state = PlannerState()
    tp = min(gpus, 8)
    full_prompt = min(4096, model.max_context_tokens // 2)

    base = compute_prefill(
        model,
        tp,
        1,
        1,
        1,
        full_prompt,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        prec,
        state.prefill_efficiency,
        kv_residency_seq_len=full_prompt,
    )
    assert base is not None, f"expected {model_key} to fit prefill on {tp}x{gpu_key}"
    assert base.max_batch >= 1 and math.isfinite(base.max_batch)

    for hit_rate in (0.5, 1.0):
        miss_len = max(1, int(round(full_prompt * (1.0 - hit_rate))))
        cached = compute_prefill(
            model,
            tp,
            1,
            1,
            1,
            miss_len,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.prefill_efficiency,
            kv_residency_seq_len=full_prompt,
        )
        assert cached is not None
        assert math.isfinite(cached.max_batch) and cached.max_batch >= 1
        assert cached.max_batch <= base.max_batch, (
            f"prefix hit {hit_rate} inflated max_batch for {model_key}: "
            f"{cached.max_batch} > {base.max_batch}"
        )

    # Exceeding max_context_tokens must fail closed (never silently truncate).
    over = compute_prefill(
        model,
        tp,
        1,
        1,
        1,
        model.max_context_tokens + 1,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        prec,
        state.prefill_efficiency,
    )
    assert over is None, f"{model_key} failed to reject overlength prefill"


# ---------------------------------------------------------------------------
# 3. Recurrent state invariance & active-vs-resident weight upper bound
# ---------------------------------------------------------------------------


def test_recurrent_state_is_finite_and_non_increasing_with_tp():
    hybrid_models = [m for m in MODELS.values() if m.linear_attention_layers > 0]
    assert hybrid_models, "expected hybrid/linear-attention models in catalog"
    for model in hybrid_models:
        s1 = per_replica_recurrent_state_bytes(model, "bf16", 1, 1)
        s2 = per_replica_recurrent_state_bytes(model, "bf16", 1, 2)
        assert s1 >= 0 and math.isfinite(s1), model.key
        assert 0 <= s2 <= s1 + 1e-6, (model.key, s1, s2)


def test_single_position_active_weight_reads_never_exceed_resident_weights():
    for key, model in MODELS.items():
        if model.parameter_passes > 1:
            continue
        prec = model.native_precision_key
        wm = model.weight_memory(prec)
        resident = wm.gpu_bytes + wm.host_bytes
        active = _active_weight_bytes(model, prec, phase="decode", positions=1, reuse=1.0)
        assert active >= 0 and math.isfinite(active), key
        assert active <= resident * 1.001, (
            f"{key} ({prec}) active 1-pos reads ({active:,.0f}) exceed resident ({resident:,.0f})"
        )


# ---------------------------------------------------------------------------
# 4. Auto speculative decoding never regresses baseline fit
# ---------------------------------------------------------------------------


def test_auto_speculative_decoding_never_displaces_runnable_deployment():
    state = PlannerState(gpus=[GpuPool(1, "H100", 4)])
    add_model(state, "g31")
    am = state.models[0]
    baseline_info = get_model_info(state, am)
    assert baseline_info["runnable"]

    set_model_spec(state, am.uid, "mtp", 0)
    spec_info = get_model_info(state, am)
    assert spec_info["runnable"], "enabling Auto speculation broke a runnable deployment"
    assert spec_info["max_slots"] >= 1


# ---------------------------------------------------------------------------
# 5. Universal Fit-Consistency Contract (picker == add == eval == card == econ)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gpu_key,gpu_count,model_key",
    [
        ("H100", 1, "l8"),
        ("B200", 2, "q35"),
        ("RTX4090", 1, "q08"),
        ("MI355X", 2, "ms4"),
        ("MAC_STUDIO_M5_ULTRA_256", 1, "l8"),
        ("H100", 1, "granite-4.0-1b-speech"),
        ("H100", 1, "bge-m3"),
        ("H100", 1, "granite-switch-4.1-8b-decision"),
    ],
)
def test_picker_fit_add_evaluate_card_and_layout_agree(
    gpu_key: str, gpu_count: int, model_key: str
):
    model = MODELS[model_key]
    state = PlannerState(gpus=[GpuPool(1, gpu_key, gpu_count)])
    row = picker_row(state, model, panel_quality_floor(state), not model.is_asr_model)
    assert row.passes_fit, f"expected {model_key} to fit {gpu_count}x{gpu_key}: {row.fit_label}"

    add_model(state, model_key)
    am = state.models[0]
    gpu = state.gpus[0].gpu

    # Single physical layout invariant (no prefill/decode split double-counting).
    assert (am.tp, am.pp, am.dp) == (am.prefill_tp, am.prefill_pp, am.prefill_dp)
    assert am.gpu_count > 0 and am.tp * am.pp * am.dp == am.gpu_count

    evaluation = evaluate_deployment(state, am, gpu)
    assert evaluation.physical_issue is None
    info = get_model_info(state, am)
    assert info["runnable"]
    if not (model.is_asr_model or model.is_embedding_model or model.is_decision_model):
        assert info["max_slots"] >= 1

    # Exhausting per-GPU memory must consistently mark non-runnable across all views.
    state.profiled_non_kv_gb = gpu.mem / 1e9 + 10.0
    assert evaluate_deployment(state, am, gpu).physical_issue is not None
    assert not resolve_deployment(state).decode
    assert not get_model_info(state, am)["runnable"]
    if not (model.is_asr_model or model.is_embedding_model or model.is_decision_model):
        proj = compute_revenue_projection(state, include_recommendations=False)
        assert proj["models"][0]["daily_tokens_cap"] == 0


# ---------------------------------------------------------------------------
# 6. Machine packing and pipeline boundary counts agree across shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tp,pp,dp,node_size",
    [
        (1, 4, 2, 8),
        (2, 4, 1, 4),
        (4, 3, 1, 6),
        (2, 2, 2, 4),
        (1, 2, 3, 2),
    ],
)
def test_machine_map_and_pp_boundaries_agree_across_shapes(
    tp: int, pp: int, dp: int, node_size: int
):
    gpu_count = tp * pp * dp
    gpu = replace(GPUS["H100"], node_size=node_size)
    machines = _machines(tp, pp, dp, node_size, gpu_count)
    occupied = sum(slot["rep"] is not None for machine in machines for slot in machine)
    assert occupied == gpu_count
    intra, inter = _pp_boundary_counts(tp, pp, gpu)
    assert intra + inter == pp - 1
    assert intra >= 0 and inter >= 0


# ---------------------------------------------------------------------------
# 7. Modality isolation: non-text models never leak into text charts
# ---------------------------------------------------------------------------


def test_non_text_models_never_alter_text_generation_charts():
    state = PlannerState(gpus=[GpuPool(1, "H100", 4)])
    add_model(state, "l8")
    before_user = chart_user_pareto(state, deployment=resolve_deployment(state))
    before_proc = chart_processing_pareto(state, [1, 4, 16])

    add_model(state, "granite-4.0-1b-speech")
    add_model(state, "bge-m3")
    add_model(state, "granite-switch-4.1-8b-decision")

    assert chart_user_pareto(state, deployment=resolve_deployment(state)) == before_user
    assert chart_processing_pareto(state, [1, 4, 16]) == before_proc


# ---------------------------------------------------------------------------
# 8. Economics conservation, unknown-TCO gating, and strict JSON API output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("price_driven", [False, True])
@pytest.mark.parametrize("cloud_enabled", [False, True])
def test_economics_conserves_volume_and_apis_emit_strict_json(
    price_driven: bool, cloud_enabled: bool
):
    state = create_default_state()
    state.price_driven_demand = price_driven
    state.cloud_enabled = cloud_enabled
    proj = compute_revenue_projection(state, include_recommendations=False)

    for row in proj["projects"]:
        demand = row["tokens_day"]
        served_local = row["served"]
        served_cloud = row.get("spilled", 0.0) + row.get("leaked", 0.0)
        unserved = row.get("destroyed", 0.0)
        assert served_local >= 0 and served_cloud >= 0 and unserved >= 0
        assert served_local + served_cloud + unserved == pytest.approx(demand, rel=1e-5, abs=1.0), (
            row["name"]
        )

    # Strict JSON check (allow_nan=False) on both browser chart API and stateless v1 API.
    app = create_test_app()
    client = app.test_client()
    visitor, tab = str(uuid.uuid4()), str(uuid.uuid4())
    client.set_cookie(VISITOR_COOKIE, visitor)
    headers = {"X-Tab-ID": tab}
    session_store.replace_scope_states(f"{visitor}:{tab}", state, None)

    chart_resp = client.get("/api/chart-data", headers=headers)
    assert chart_resp.status_code == 200
    json.dumps(chart_resp.get_json(), allow_nan=False)

    api_resp = client.post(
        "/api/v1/calculate",
        json={"scenario": serialize_scenario(state, None)},
    )
    assert api_resp.status_code == 200
    json.dumps(api_resp.get_json(), allow_nan=False)


# ---------------------------------------------------------------------------
# 9. Scenario roundtrip idempotence & cache-key sensitivity
# ---------------------------------------------------------------------------


def test_diverse_ab_scenario_roundtrips_idempotently():
    panel_a = PlannerState(gpus=[GpuPool(1, "H100", 8, gpus_per_machine=4)])
    add_model(panel_a, "l8")
    add_model(panel_a, "g31")
    add_model(panel_a, "granite-4.0-1b-speech")
    add_model(panel_a, "bge-m3")
    add_model(panel_a, "granite-switch-4.1-8b-decision")
    set_model_spec(panel_a, panel_a.models[1].uid, "mtp", 0)
    panel_a.projects = [
        Project(101, "Custom coding", 0.5, 5e8, 4.0, prefix_hit_rate=0.35),
        Project(102, "Speech", 0.2, 43_200, 1.0, workload_kind="asr"),
    ]
    normalize_projects(panel_a)
    panel_b = copy.deepcopy(panel_a)
    panel_b.mu = 0.85

    first = serialize_scenario(panel_a, panel_b)
    assert all(not k.startswith("_") for k in first["panel_a"])
    assert all(not k.startswith("_") for k in first["panel_b"])
    restored_a, restored_b = deserialize_scenario(first)
    assert restored_b is not None
    assert restored_a.prefix_hit_rate == pytest.approx(0.35)
    assert len(restored_a.models) == len(panel_a.models)
    assert len(restored_a.projects) == len(panel_a.projects)
    # Roundtrip must be strictly idempotent after first normalization.
    second = serialize_scenario(restored_a, restored_b)
    restored_a2, restored_b2 = deserialize_scenario(second)
    assert restored_b2 is not None
    assert scenario_fingerprint(restored_a2) == scenario_fingerprint(restored_a)
    assert scenario_fingerprint(restored_b2) == scenario_fingerprint(restored_b)


def test_chart_cache_keys_distinguish_mode_speed_target_and_panel_b():
    app = create_test_app()
    client = app.test_client()
    visitor, tab = str(uuid.uuid4()), str(uuid.uuid4())
    client.set_cookie(VISITOR_COOKIE, visitor)
    headers = {"X-Tab-ID": tab}
    scope = f"{visitor}:{tab}"
    state = session_store.get_state(scope)
    state.mode = "userpareto"

    r_base = client.get("/api/chart-data", headers=headers)
    r_target = client.get("/api/chart-data?user_target=40", headers=headers)
    assert r_base.headers["ETag"] != r_target.headers["ETag"]

    state.mode = "processingpareto"
    r_mode = client.get("/api/chart-data", headers=headers)
    assert r_mode.headers["ETag"] != r_base.headers["ETag"]

    state.mode = "userpareto"
    session_store.duplicate_compare_state(scope).mu = 0.82
    r_cmp = client.get("/api/chart-data", headers=headers)
    assert r_cmp.headers["ETag"] != r_base.headers["ETag"]


# ---------------------------------------------------------------------------
# 10. Universal mutation route fuzzing: never 500, always atomic on 400
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/gpu/add", {"gpu_type": "NONEXISTENT_GPU", "count": "1"}),
        ("/gpu/add", {"gpu_type": "H100", "count": "NaN"}),
        ("/gpu/qty", {"uid": "1", "delta": "inf"}),
        ("/gpu/cost", {"uid": "1", "value": "-inf"}),
        ("/gpu/machines", {"uid": "1", "node_size": "0", "inter_node_bw": "NaN"}),
        ("/model/add", {"model_key": "nonexistent-model-xyz"}),
        ("/model/count", {"uid": "1", "count": "NaN"}),
        ("/model/prec", {"uid": "1", "prec": "bogus-prec"}),
        ("/model/spec", {"uid": "1", "method": "bogus", "k": "999"}),
        ("/settings/float", {"key": "mu", "value": "NaN"}),
        ("/settings/float", {"key": "mu", "value": "1e400"}),
        ("/settings/int", {"key": "__class__", "value": "1"}),
        ("/settings/non-kv", {"value": "inf"}),
        ("/dist/slide", {"kind": "in", "index": "0", "value": "NaN"}),
        ("/task/length", {"kind": "in", "value": "999999999"}),
        ("/project/set", {"uid": "1", "field": "scale_value", "value": "1e400"}),
        ("/scenario/import", {"json": '{"type":"gpullm-scenario","panel_a":{"mu":NaN}}'}),
        ("/use-cases/definition/set", {"key": "coding", "field": "scale_value", "value": "inf"}),
    ],
)
def test_mutation_routes_reject_malformed_inputs_atomically_without_500(
    path: str, payload: dict[str, str]
):
    app = create_test_app(REQUEST_RATE_LIMIT=100_000)
    client = app.test_client()
    visitor, tab = str(uuid.uuid4()), str(uuid.uuid4())
    client.set_cookie(VISITOR_COOKIE, visitor)
    headers = {"X-Tab-ID": tab}
    scope = f"{visitor}:{tab}"
    assert client.get("/session/sync", headers=headers).status_code == 200

    state = session_store.get_state(scope)
    before_export = serialize_scenario(state, session_store.get_compare_state(scope))
    before_rev = state.revision

    response = client.post(path, data={**payload, "tab_id": tab}, headers=headers)
    assert response.status_code != 500, f"{path} returned 500 on {payload}: {response.data[:200]!r}"
    if response.status_code == 400:
        after_export = serialize_scenario(state, session_store.get_compare_state(scope))
        assert after_export == before_export, f"{path} mutated state on 400 for {payload}"
        assert state.revision == before_rev, f"{path} bumped revision on 400 for {payload}"
    assert client.get("/session/sync", headers=headers).status_code == 200
