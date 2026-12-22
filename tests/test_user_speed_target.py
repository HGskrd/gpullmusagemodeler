"""User Pareto target points must be feasible integer request batches."""

import json
from dataclasses import replace

import pytest
from app_factory import create_test_app

from engine.placement.resolution import resolve_deployment
from presentation.chart_payload import _build_chart_payload
from presentation.series.generation import _decode_evaluator, _target_capacity, chart_user_pareto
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
    # Auto tests the measured shorter depths at each integer load.
    assert [passing(ds, 50) for ds in (auto, off, fixed)] == [65, 59, 63]
    for ds in (auto, off, fixed):
        assert ds["tension"] == 0
        by_load = {p["users"]: p for p in ds["data"]}
        assert {59, 60, 63, 64, 65, 66} <= by_load.keys()
        n = passing(ds, 50)
        assert by_load[n]["lat"] <= 20 < by_load[n + 1]["lat"]
        assert by_load[n]["y"] == pytest.approx(1000 / by_load[n]["lat"])
    assert [p["spec_k"] for p in auto["data"] if p["x"] == 65] == [4]
    assert all(a["y"] >= b["y"] for a, b in zip(auto["data"], off["data"]))


def test_auto_threshold_search_handles_recovery_and_subthreshold_gains():
    # Auto can briefly rise when it first clears the 1% switch. At 34 users
    # the faster draft still loses the policy decision to Off.
    state = replace(flash("deepseek-v4.1-flash"), expert_reuse=1.0, link_eff=0.0)
    reference, _ = chart_user_pareto(
        state, list(range(1, 66)), deployment=resolve_deployment(state)
    )
    # Preserve the decode-only switch regression independently of prompt timing.
    am = resolve_deployment(state).decode[0]
    _, evaluate = _decode_evaluator(state, am, am.model, check_workload=True)
    for target, expected in ((103.4, 35), (104, 33), (645, 1), (726, 0)):
        assert _target_capacity(evaluate, target) == passing(reference, target) == expected


def test_speed_target_applies_to_the_slowest_replica():
    state = flash()
    state.models = [replace(state.models[1], gpu_count=16, dp=2, prefill_dp=2)]
    (ds,) = _build_chart_payload(state, None, user_target=50)["datasets"]
    assert passing(ds, 50) == 118
    next_point = next(p for p in ds["data"] if p["users"] == 119)
    assert next_point["y"] < 50
    assert next_point["total_tps"] == round(119 * next_point["y"])


def test_speed_target_is_local_to_chart_requests_and_part_of_the_cache_key():
    client = create_test_app().test_client()
    payload = serialize_scenario(flash(), None)
    assert client.post("/scenario/import", data={"json": json.dumps(payload)}).status_code == 200
    first = client.get("/api/chart-data?user_target=50")
    assert first.json["user_target"] == 50
    assert [passing(ds, 50) for ds in first.json["datasets"]] == [65, 59]
    changed = client.get(
        "/api/chart-data?user_target=51", headers={"If-None-Match": first.headers["ETag"]}
    )
    assert changed.status_code == 200
    assert [passing(ds, 51) for ds in changed.json["datasets"]] == [63, 58]
    for target in ("", "nan", "inf", "-10"):
        assert "user_target" not in client.get(f"/api/chart-data?user_target={target}").json
    mode = client.post(
        "/mode?user_target=1",
        headers={"X-Mode-Switch": "json"},
        data={"mode": "usercapacity", "need_chart": "1", "need_slots": "0"},
    ).json["chart"]
    assert mode["user_target"] == 1
    assert [passing(ds, 1) for ds in mode["datasets"]] == [2464, 2464]


def test_sustained_target_matches_mixed_workload_and_disambiguates_unassigned_copy():
    from engine.inference.processing import compute_data
    from engine.market.demand import workload_profile

    state = PlannerState(gpus=[GpuPool(1, "RTXPRO6000_BW_WS", 12)])
    layouts = [(1, 1), (2, 1), (1, 3), (2, 3)]
    for uid, (tp, dp) in enumerate(layouts, 2):
        state.models.append(
            ModelAssignment(
                uid,
                "mistral-5-nano",
                1,
                tp * dp,
                tp,
                dp,
                "mxfp4",
                execution_backend="auto",
                kv_precision="auto",
                recurrent_precision="auto",
            )
        )
    assert "notices" not in _build_chart_payload(state, None)
    state.models.append(replace(state.models[0], uid=6, gpu_count=0))
    data = _build_chart_payload(state, None, user_target=50)
    assert data["notices"] == [
        "Mistral 5 Nano Preview · assignment 5 has no GPU and is excluded from this chart."
    ]
    assert [passing(ds, 50) for ds in data["datasets"]] == [10, 22, 30, 66]
    profile = workload_profile(state)
    for am, ds in zip(state.models, data["datasets"]):
        n = passing(ds, 50)
        layout = (am.tp, 1, am.dp)
        for users in (n, n + 1):
            p = next(p for p in ds["data"] if p["users"] == users)
            result = compute_data(
                am.model,
                layout,
                layout,
                users,
                profile["in_len"],
                profile["out_len"],
                state.gpus[0].gpu,
                state.mu,
                state.profiled_non_kv_gb,
                am.prec,
                state.prefix_hit_rate,
                state.prefill_efficiency,
                state.decode_efficiency,
            )
            assert p["y"] == pytest.approx(result.rps * profile["out_len"] / users)
            assert (p["y"] >= 50) == (users == n)
    state.prefix_hit_rate = 0.95
    cached = _build_chart_payload(state, None, user_target=50)
    assert passing(cached["datasets"][-1], 50) > 66
    state.models = [state.models[-1]]
    assert "not deployed" in _build_chart_payload(state, None)["notices"][0]
