"""Full-pool feasibility, Spark allocation objectives and launch constraints."""

import json
import uuid

import pytest
from app_factory import create_test_app

from data import GPUS, MODELS, configured_model, default_artifact_id
from data.deepseek_spark import FLASH_1214, FLASH_1214_QUAD, FLASH_1214_SINGLE
from domain.assignments import GpuPool, pool_gpu
from domain.configuration import PlannerState
from domain.hardware import set_gpu_machines
from engine.inference.execution import resolve_execution
from engine.inference.memory import compute_memory, spark_required_bytes
from engine.inference.strategies import valid_strategies
from engine.placement.allocations import apply_allocation
from engine.placement.resolution import assignment_issue, resolve_deployment
from engine.placement.strategies import retune_models
from planner_service import add_model, set_model_gpu_count
from presentation.deployment_options import deployment_options
from presentation.placement_view import machine_controls, machine_options
from presentation.reports import format_projection_report
from presentation.series.generation import chart_user_pareto
from scenarios import deserialize_scenario, serialize_scenario
from web.session_store import _states, get_compare_state

FLASH = "deepseek-v4.1-flash-1214"
MISTRAL = "mistral-5-flash"
NATIVE = FLASH_1214_QUAD.profile.artifact_id


def pair():
    state = PlannerState(gpus=[GpuPool(901, "DGX_SPARK", 8)])
    for key in (FLASH, MISTRAL):
        add_model(state, key)
        set_model_gpu_count(state, state.models[-1].uid, 4)
    return state, state.gpus[0]


def split(plan):
    return tuple(o.assignment.gpu_count for o in plan.options)


def test_machine_comparison_never_scores_partial_results():
    state, pool = pair()
    assert machine_controls(state, pool)["sizes"] == [1]
    result = machine_options(state, pool)
    assert result["networks"] == [100, 200]
    assert result["current"]["own_tps"] == 353
    assert result["best"]["layouts"] == "TP2×DP2 + TP4"
    blocked = result["grid"][0]["cells"][0]
    assert "DeepSeek" in blocked["issue"] and "200 Gb/s" in blocked["issue"]
    assert not blocked["tps"] and not blocked["is_best"] and not blocked["delta"]
    state.mu = 0.88
    assert machine_options(state, pool)["best"] is None


def test_spark_topology_cannot_pool_nodes_or_overstate_links():
    state, pool = pair()
    for size, rate in [(2, 0), (1, 400)]:
        with pytest.raises(ValueError):
            set_gpu_machines(state, pool.uid, size, rate)
    assert pool_gpu("DGX_SPARK", 4, 800).node_size == 1
    old = serialize_scenario(state, None)
    entry = old["panel_a"]["gpus"][0]
    entry.pop("spark_fabric")
    entry.update(gpus_per_machine=4, network_gbps_per_gpu=800)
    restored, _ = deserialize_scenario(old)
    assert restored.gpus[0].machine_count == 8
    assert restored.gpus[0].gpu.inter_node_bw == 25e9
    for mode in ("ring", "switch", "pairs"):
        set_gpu_machines(state, pool.uid, 0, 200, mode)
        assert pool.gpu.spark_fabric == mode
        model = state.models[1].model
        layouts = valid_strategies(model, 4, pool.gpu, 0.9, 4, "mxfp4")
        assert ((4, 1, 1) in layouts) == (mode != "pairs")
        assert ((2, 2, 1) in layouts) == (mode == "switch")
        assert bool(assignment_issue(state, state.models[0])) == (mode == "switch")
        retune_models(state, preserve_existing=False)
        assert bool(assignment_issue(state, state.models[1])) == (mode == "pairs")
        if mode == "switch":
            assert not deployment_options(state, pool)["plans"]
        # The next selection starts with the original paired layout.
        state, pool = pair()


def test_exhaustive_splits_targets_and_failure_are_model_specific():
    state, pool = pair()
    before = serialize_scenario(state, None)
    result = deployment_options(state, pool)
    assert {split(plan) for plan in result["plans"]} == {
        (2, 3),
        (2, 4),
        (2, 5),
        (2, 6),
        (4, 3),
        (4, 4),
    }
    assert split(result["best"]) == (4, 4)
    assert [(o.load.users, o.load.peak, o.remaining) for o in result["best"].options] == [
        (8, 88, 4),
        (5, 265, 0),
    ]
    assert any(
        n == 6 and m == 2 and "131.19 GB" in reason for n, m, _, reason in result["excluded"]
    )
    assert split(deployment_options(state, pool, "efficiency")["best"]) == (2, 4)
    assert split(
        deployment_options(state, pool, "efficiency", demand={state.models[0].uid: 5})["best"]
    ) == (4, 4)
    assert deployment_options(state, pool, "interactive", 50)["best"] is None
    peak = deployment_options(state, pool, "throughput", 50)
    assert peak["best"].peak == 353
    assert deployment_options(state, pool, "redundancy")["best"] is None
    assert serialize_scenario(state, None) == before
    pool.count = 12
    survival = deployment_options(state, pool, "redundancy")
    assert split(survival["best"]) == (4, 8)
    assert [o.remaining for o in survival["best"].options] == [4, 5]
    pool.count = 65
    limited = deployment_options(state, pool)
    assert limited["limit_notice"] and not limited["plans"] and not limited["reasons"]


def test_staged_assignments_do_not_disappear_and_non_llm_capacity_stays_reserved():
    state, pool = pair()
    set_model_gpu_count(state, state.models[1].uid, 0)
    pool.count = 4
    failed = deployment_options(state, pool)
    assert not failed["plans"] and "2 + 3 needs 5" in failed["reasons"][0]
    pool.count = 8
    add_model(state, "granite-4.0-1b-speech")
    pinned = state.models[-1]
    result = deployment_options(state, pool)
    assert result["available"] == 8 - pinned.gpu_count
    assert len(result["best"].options) == 2
    apply_allocation(state, result["best"])
    assert state.models[-1] is pinned
    assert all(assignment_issue(state, a) is None for a in state.models)


def test_native_spark_recipe_has_separate_residency_cache_and_identity():
    state, pool = pair()
    am = state.models[0]
    assert am.artifact_id == FLASH_1214.profile.artifact_id
    assert NATIVE != default_artifact_id(MODELS[FLASH], "mxfp4")
    result = deployment_options(state, pool, artifacts={am.uid: NATIVE})
    rows = result["recipes"][am.uid]
    assert [row["count"] for row in rows] == [1, 2, 4, 4]
    assert rows[0]["issue"].startswith("Needs a 95% cap")
    assert rows[0]["recipe"] is FLASH_1214_SINGLE
    assert rows[1]["recipe"].top1_agreement_pct == 97.13
    assert [row["option"].load.users for row in rows[1:]] == [4, 8, 10]
    assert am.model.spark_recipe is FLASH_1214
    apply_allocation(state, result["best"])
    applied = state.models[0]
    assert applied.artifact_id == NATIVE
    assert (applied.tp, applied.pp, applied.dp) == (4, 1, 1)
    assert (applied.prefill_tp, applied.prefill_pp, applied.prefill_dp) == (4, 1, 1)
    model = applied.model
    assert model.weight_bytes("mxfp4") == 510_286_023_000
    assert model.host_weight_bytes("mxfp4") == 0
    assert model.gpu_weight_bytes("mxfp4") == 4 * 72.38 * (1 << 30)
    assert not model.available_spec_profiles
    resolved = resolve_deployment(state)
    mem = resolved.decode[0].decode_mem
    assert mem.weights + mem.profiled_non_kv + mem.kv_reserved == pytest.approx(
        spark_required_bytes(FLASH_1214_QUAD, 4)
    )
    assert mem.kv_budget == mem.kv_reserved == 16 * (1048576 * 890 + 40 * 256 * 528)
    assert mem.profiled_non_kv == 16 * (1 << 30)
    curve = chart_user_pareto(state, [1, 16, 17], deployment=resolved)[0]
    assert "EXL3" not in curve["short_label"] and "DSGB10" in curve["label"]
    assert curve["data"][-1]["x"] == curve["stream_limit"] == 16
    assert FLASH_1214_QUAD.source in format_projection_report(state, None)
    for count in (1, 2, 3, 5, 6):
        assert not valid_strategies(model, count, pool.gpu, 0.9, 4, "mxfp4")
    for mode in ("ring", "switch"):
        gpu = pool_gpu("DGX_SPARK", 1, 200, mode)
        assert valid_strategies(model, 8, gpu, 0.9, 4, "mxfp4") == [(4, 1, 2)]
    for gpu in (
        pool_gpu("DGX_SPARK", 1, 100),
        pool_gpu("DGX_SPARK", 1, 200, "pairs"),
        GPUS["H100"],
    ):
        assert resolve_execution(gpu, model, "mxfp4").status == "unsupported"
    assert not compute_memory(model, 4, 1, pool.gpu, 0.85, 4, "mxfp4", state.decode_efficiency)
    assert not compute_memory(
        configured_model(FLASH, NATIVE, "auto", "bf16", "auto"),
        4,
        1,
        pool.gpu,
        0.9,
        4,
        "mxfp4",
        state.decode_efficiency,
    )
    set_gpu_machines(state, pool.uid, 1, 200, "ring")
    restored, _ = deserialize_scenario(serialize_scenario(state, None))
    assert restored.gpus[0].spark_fabric == "ring"
    assert restored.models[0].artifact_id == NATIVE
    assert resolve_deployment(restored).decode[0].decode_mem == mem


def test_route_recomputes_before_atomic_apply_and_keeps_comparison_isolated():
    state, _ = pair()
    client = create_test_app().test_client()
    tab = uuid.uuid4().hex
    headers = {"X-Tab-ID": tab}
    scenario = serialize_scenario(state, state)
    assert (
        client.post(
            "/scenario/import", data={"json": json.dumps(scenario)}, headers=headers
        ).status_code
        == 200
    )
    scope = next(key for key in _states if key.endswith(":" + tab))
    a = _states[scope]
    panel_b = get_compare_state(scope)
    before_b = serialize_scenario(panel_b, None)
    pool = a.gpus[0]
    before = serialize_scenario(a, None)
    args = {"uid": pool.uid, "objective": "efficiency", "panel": "A"}
    url = "/gpu/deployments"
    response = client.get(url, query_string=args, headers=headers)
    plan = deployment_options(a, pool, "efficiency")["best"]
    assert response.status_code == 200 and plan.key in response.text
    assert "Apply split 2 + 4" in response.text and "131.19 GB" in response.text
    assert response.headers["Cache-Control"] == "no-store"
    for overrides in (
        {"target": "nan"},
        {"objective": "cost"},
        {f"users_{a.models[1].uid}": 0},
        {f"recipe_{a.models[1].uid}": NATIVE},
    ):
        assert client.get(url, query_string=args | overrides, headers=headers).status_code == 400
    assert (
        client.post(
            "/gpu/machines", data={"uid": pool.uid, "gpus_per_machine": 2}, headers=headers
        ).status_code
        == 400
    )
    args.update(revision=a.revision, plan=plan.key)
    for bad in ({"plan": "garbage"}, {"revision": -1}):
        assert client.post(url, data=args | bad, headers=headers).status_code == 409
    assert serialize_scenario(a, None) == before
    assert client.post(url, data=args, headers=headers).status_code == 200
    assert [m.gpu_count for m in a.models] == [2, 4]
    assert client.post(url, data=args, headers=headers).status_code == 409
    assert serialize_scenario(get_compare_state(scope), None) == before_b
    b_args = {"panel": "B", "uid": panel_b.gpus[0].uid, f"recipe_{panel_b.models[0].uid}": NATIVE}
    preview = client.get(url, query_string=b_args, headers=headers)
    native = deployment_options(
        panel_b, panel_b.gpus[0], artifacts={panel_b.models[0].uid: NATIVE}
    )["best"]
    assert native.key in preview.text and "Previewing" in preview.text
    assert (
        client.post(
            url, data=b_args | {"revision": panel_b.revision, "plan": native.key}, headers=headers
        ).status_code
        == 200
    )
    assert get_compare_state(scope).models[0].artifact_id == NATIVE
    assert a.models[0].artifact_id == FLASH_1214.profile.artifact_id
