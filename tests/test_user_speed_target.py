"""User Pareto target points must be feasible integer decode batches."""

import json
from dataclasses import replace

import pytest
from app_factory import create_test_app

from engine.placement.resolution import resolve_deployment
from presentation.chart_payload import _build_chart_payload
from presentation.series.generation import chart_user_pareto
from scenarios import serialize_scenario
from state import GpuPool, ModelAssignment, PlannerState


def flash(key="deepseek-v4.1-flash-1214"):
    am = ModelAssignment(2, key, 1, 8, 8, 1, "mxfp4", spec_method="dspark")
    return PlannerState(
        gpus=[GpuPool(1, "H100", 16)],
        models=[am, replace(am, uid=3, spec_method="off")],
    )


def passing(ds, target):
    return max((p["x"] for p in ds["data"] if p["y"] >= target), default=0)


def test_target_samples_are_shared_across_panels_and_use_the_unrounded_speed():
    state = flash()
    b = replace(state, models=[replace(state.models[0], spec_k=5)], spec_acceptance=0.6)
    payload = _build_chart_payload(state, b, user_target=50)
    auto, off, fixed = payload["datasets"]
    assert "8× A100" in auto["acceptance_note"]
    assert "acceptance_note" not in off and "acceptance_note" not in fixed
    # The former five-draft prior crossed at 384. Its old interpolated marker
    # was 375. The 1214 profile now also tests the measured shorter depths.
    assert [passing(ds, 50) for ds in (auto, off, fixed)] == [539, 138, 384]
    for ds in (auto, off, fixed):
        assert ds["tension"] == 0
        by_load = {p["users"]: p for p in ds["data"]}
        assert {138, 139, 384, 385, 539, 540} <= by_load.keys()
        n = passing(ds, 50)
        assert by_load[n]["lat"] <= 20 < by_load[n + 1]["lat"]
        assert by_load[n]["y"] == pytest.approx(1000 / by_load[n]["lat"])
    assert [p["spec_k"] for p in auto["data"] if p["x"] == 539] == [3]
    assert all(a["y"] >= b["y"] for a, b in zip(auto["data"], off["data"]))


def test_auto_threshold_search_handles_recovery_and_subthreshold_gains():
    # Auto can briefly rise when it first clears the 1% switch. At 34 users
    # the faster draft still loses the policy decision to Off.
    state = flash("deepseek-v4.1-flash")
    reference, _ = chart_user_pareto(
        state, list(range(1, 66)), deployment=resolve_deployment(state)
    )
    for target, expected in ((103.4, 35), (104, 33), (645, 1), (726, 0)):
        auto, _ = _build_chart_payload(state, None, user_target=target)["datasets"]
        assert passing(auto, target) == passing(reference, target) == expected


def test_speed_target_applies_to_the_slowest_replica():
    state = flash()
    state.models = [replace(state.models[1], gpu_count=16, dp=2, prefill_dp=2)]
    (ds,) = _build_chart_payload(state, None, user_target=50)["datasets"]
    assert passing(ds, 50) == 276
    next_point = next(p for p in ds["data"] if p["users"] == 277)
    assert next_point["y"] < 50 <= next_point["total_tps"] / 277


def test_speed_target_is_local_to_chart_requests_and_part_of_the_cache_key():
    client = create_test_app().test_client()
    payload = serialize_scenario(flash(), None)
    assert client.post("/scenario/import", data={"json": json.dumps(payload)}).status_code == 200
    first = client.get("/api/chart-data?user_target=50")
    assert first.json["user_target"] == 50
    assert [passing(ds, 50) for ds in first.json["datasets"]] == [539, 138]
    changed = client.get(
        "/api/chart-data?user_target=50.1", headers={"If-None-Match": first.headers["ETag"]}
    )
    assert changed.status_code == 200
    assert [passing(ds, 50.1) for ds in changed.json["datasets"]] == [537, 137]
    for target in ("", "nan", "inf", "-10"):
        assert "user_target" not in client.get(f"/api/chart-data?user_target={target}").json
    mode = client.post(
        "/mode?user_target=1",
        headers={"X-Mode-Switch": "json"},
        data={"mode": "usercapacity", "need_chart": "1", "need_slots": "0"},
    ).json["chart"]
    assert mode["user_target"] == 1
    assert [passing(ds, 1) for ds in mode["datasets"]] == [2464, 2464]
