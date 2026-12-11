"""Decision-analysis regressions. All rates here are synthetic test values."""

import copy

import pytest
from app_factory import create_test_app

from engine.economics import compute_revenue_projection
from engine.evidence import calibration, collect, queue_trace
from engine.planning import report
from engine.workloads import shapes
from planner_service import deserialize_scenario
from scenarios import serialize_scenario
from state import (
    GpuPool,
    ModelAssignment,
    PlannerState,
    Project,
    _add_project_from_preset,
    _sync_aggregate_distribution,
)


def portfolio():
    return PlannerState(
        gpus=[GpuPool(1, "H100", 1, cost_per_gpu_hour=1)],
        models=[ModelAssignment(2, "mi7", 1, 1, 1, 1, "bf16")],
        projects=[Project(3, "Chat", 0.1, 100000, 2, min_success_rate=0.5)],
    )


def test_portfolio_mean_cannot_disable_short_work():
    s = portfolio()
    s.cloud_enabled = False

    def run():
        _sync_aggregate_distribution(s)
        return compute_revenue_projection(s, False)

    before = run()
    s.projects.append(
        Project(4, "Long", 0.1, 1e8, 2, in_pre="Long doc", out_pre="Long doc", min_success_rate=0.5)
    )
    after = run()
    assert after["models"][0]["runnable"]
    assert (
        after["projects"][0]["served"] == pytest.approx(before["projects"][0]["served"]) == 100000
    )
    assert after["projects"][1]["served"] == 0


def test_request_mass_context_and_accounting():
    s = portfolio()
    sizes = list(shapes(s.projects[0]))
    assert sum(share for _, share in sizes) == pytest.approx(1)
    result = report(s, {})["current"]
    w = result["rows"][0]
    assert w["demand"] == pytest.approx(1e5)
    assert w["served"] + w["cloud"] + w["lost"] == pytest.approx(w["demand"])
    assert w["reasons"]["Context"] > 0
    assert w["local_requests"] / w["requests"] > w["served"] / w["demand"] > 0
    assert all(0 < pt["operating"] <= pt["rps"] <= pt["peak"] for pt in result["probes"])


def test_fixed_reference_and_unknown_prices():
    s = portfolio()
    s.cloud_enabled = False
    a = report(s, {})["current"]
    s.cloud_enabled = True
    b = report(s, {})["current"]
    assert a["business"] == b["business"] > 0
    assert a["avoided"] == b["avoided"] > 0
    assert a["api"] == 0 and b["api"] > 0
    assert b["cost"] == pytest.approx(24 + b["api"])
    s.gpus[0].cost_per_gpu_hour = 0
    assert report(s, {"budget": 1e5})["best"] is None
    assert report(s, {"owned": True, "quotes": {"H100": 0}})["current"]["cost"] is None


def test_performance_limits_and_quality_override():
    s = portfolio()
    assert report(s, {"ttft": 0.0001})["current"]["rows"][0]["reasons"]["Latency"] > 0
    assert report(s, {"speed": 1e6})["current"]["coverage"] == 0
    s.projects[0].quality_floor = 0.9
    assert report(s, {})["current"]["coverage"] == 0
    assert report(s, {"quality": {"3/mi7": 1}})["current"]["coverage"] > 0


def test_pipeline_respects_upstream_losses_and_units():
    s = portfolio()
    s.cloud_enabled = False
    p = _add_project_from_preset(s, "search_indexing")
    s.gpus[0].count = 2
    s.models.append(ModelAssignment(8, "bge-m3", 1, 1, 1, 1, "bf16"))
    r = report(s, {"chain": [{"uid": 3}, {"uid": p.uid, "ratio": 0.2}]})["current"]
    a, b = r["rows"]
    assert b["unit"] == "input tokens"
    assert b["demand"] == pytest.approx(a["served"] * 0.2)
    assert b["served"] > 0
    with pytest.raises(ValueError):
        report(s, {"chain": [{"uid": 3}, {"uid": 3}]})


def test_matching_runs_exclude_holdouts_and_keep_estimates_separate():
    s = portfolio()
    point = report(s, {})["current"]["probes"][0]
    rows = [
        dict(
            id=point["id"],
            driver="D",
            runtime="R",
            checkpoint="C",
            run=str(i),
            rps=v,
            holdout=i == 3,
        )
        for i, v in enumerate([8, 10, 12, 100])
    ]
    fit = calibration(rows, {point["id"]: point})[point["id"]]
    assert fit["median"] == 10 and fit["fitted_error"] == pytest.approx(0.9)
    adjusted = report(s, {"records": rows})["current"]["probes"]
    assert next(p for p in adjusted if p["id"] == point["id"])["operating"] == 8
    rows[1]["driver"] = "different"
    with pytest.raises(ValueError):
        report(s, {"records": rows})


def test_queue_reconciles_and_is_seeded():
    q = queue_trace(10, 9, 5, 600, 0.5)
    assert q == queue_trace(10, 9, 5, 600, 0.5)
    assert q["dropped"] > 0 and q["p95_s"] <= 0.5
    assert q["completed"] + q["dropped"] + q["pending"] == pytest.approx(q["arrivals"])


def test_candidates_are_detached_and_reproducible():
    s = portfolio()
    snapshot = copy.deepcopy(s)
    r = report(s, {"search": True, "goal": "existing"})
    assert s == snapshot
    assert any(p["frontier"] for p in r["plans"])
    for p in r["plans"]:
        assert p["fleet"][0]["count"] == 1
        z = serialize_scenario(s, None)
        z["panel_a"].update(gpus=p["fleet"], models=p["allocation"], auto_mode=False)
        restored, _ = deserialize_scenario(z)
        assert report(restored, {})["current"]["coverage"] == pytest.approx(p["coverage"])


def test_archive_replay_keeps_project_links_without_replacing_live_session():
    client = create_test_app().test_client()
    page = client.get("/").text
    assert 'data-tab="alternatives"' in page
    assert "planning-study" not in page and "study-form" not in page
    live = client.get("/scenario/export").get_json()
    assert live["history"]["engine"]
    s = portfolio()
    payload = dict(archive=serialize_scenario(s, None), chain=[{"uid": 3}], quality={"3/mi7": 1})
    data = client.post("/econ/study", json=payload).get_json()
    assert data["result"]["current"]["rows"][0]["uid"] == 3
    assert "Local business value" in data["html"]
    assert client.get("/scenario/export").get_json()["panel_a"] == live["panel_a"]
    assert client.post("/econ/study", json={"util": 2}).status_code == 400


@pytest.mark.parametrize(
    "preset,model",
    [
        ("live_captions", "voxtral-realtime-mini-4b"),
        ("search_indexing", "bge-m3"),
        ("ticket_routing", "intern-decision-0.8b"),
    ],
)
def test_native_search_and_expansion(preset, model):
    s = portfolio()
    s.projects.clear()
    _add_project_from_preset(s, preset)
    s.models[0] = ModelAssignment(2, model, 1, 1, 1, 1, "bf16")
    assert report(s, {"search": True})["current"]["coverage"] > 0
    compute_revenue_projection(s, True)


def test_mixed_trace_and_ownership_reconcile():
    s = portfolio()
    s.projects[0].tokens_day = 1e10
    s.projects.append(Project(4, "Night", 0.1, 1e9, 3, min_success_rate=0.5, batch_eligible=True))
    out = report(
        s,
        dict(
            owned=True,
            quotes={"H100": 3650},
            finance=0,
            support=0,
            residual=0,
            electricity=0,
            life=1,
            simulate=True,
        ),
    )["current"]
    assert out["local"] == out["owned"] == pytest.approx(10)
    mixed = out["trace"]["mixed"]
    assert mixed["shapes"] > 1
    assert mixed["offered"] == pytest.approx(mixed["pending"] + mixed["dropped"] + mixed["served"])


def test_tighter_limits_do_not_add_capacity_or_bill_unserved_volume():
    s = portfolio()
    s.projects[0].tokens_day = 1e11
    a = report(s, {"offline": True})["current"]
    b = report(s, {"offline": True, "util": 0.2})["current"]
    assert b["coverage"] < a["coverage"]
    assert b["api"] == 0
    assert b["business"] == pytest.approx(b["rows"][0]["served"] * 2 / 1e6)
    s.projects[0].tokens_day = 0
    r = report(s, {"search": False})
    assert r["current"]["business"] == 0 and r["best"] is None


def test_pareto_frontier_is_not_dominated_and_expansion_respects_budget():
    r = report(portfolio(), dict(search=True, budget=24))
    assert any("Budget" in p["excluded"] for p in r["plans"])
    for p in r["plans"]:
        if p["frontier"]:
            assert p["cost"] <= 24
            assert not any(
                q["eligible"] and q["cost"] <= p["cost"] and q["coverage"] > p["coverage"]
                for q in r["plans"]
            )


def test_external_run_counters_are_distinct_from_predicted_rates():
    p = {"id": "point", "rps": 50}
    run = dict(
        id="point",
        run="a",
        driver="test",
        runtime="runtime",
        checkpoint="a",
        duration_s=10,
        completed=90,
        ttft_ms=500,
    )
    evidence = collect([p], [run])
    assert evidence["records"][0]["rps"] == 9
    assert evidence["fits"]["point"]["factor"] == pytest.approx(0.18)
    with pytest.raises(ValueError):
        collect([p], [dict(run, id="wrong")])


def test_alternatives_use_existing_workload_and_keep_export_indices():
    client = create_test_app().test_client()
    scenario = serialize_scenario(portfolio(), None)
    response = client.post("/econ/study", json={"archive": scenario, "util": 1, "search": True})
    assert response.status_code == 200
    data = response.get_json()
    html = data["html"]
    assert "<form" not in html and "<input" not in html
    assert "Current workload breakdown" in html
    assert html.count('class="alt-mark"') == len(data["result"]["plans"])
    for i, plan in enumerate(data["result"]["plans"][1:], 1):
        assert f'data-plan="{i}"' in html
        assert f'title="{plan["label"].replace("Retune · ", "Switch to ")}"' in html or plan[
            "label"
        ].startswith("Current fleet")
