"""Numerical checks for the shared, uncalibrated serving assumptions."""

from dataclasses import replace

import pytest

from data import GPUS, MODELS
from domain.efficiency import EfficiencyParams
from engine.inference.communication import communication_breakdown, link_cost
from engine.inference.hybrid import expected_experts, expert_reads
from engine.inference.overheads import _active_weight_bytes
from engine.inference.processing import compute_data
from presentation.chart_payload import _build_chart_payload
from scenarios import deserialize_scenario, serialize_scenario
from state import GpuPool, ModelAssignment, PlannerState


def test_repeated_experts_change_traffic_without_changing_shared_reads():
    m = MODELS["mistral-5-nano"]
    unique = expected_experts(512, 10, 128)
    assert expert_reads(m, 128, 1) == unique
    assert expert_reads(m, 128, 0) == 1280
    assert expert_reads(m, 128, 0.95) == pytest.approx(unique + 0.05 * (1280 - unique))
    for key in ("deepseek-v4.1-flash", "nemotron35-bolt-74b", "q08"):
        model = MODELS[key]

        def traffic(n, reuse):
            return _active_weight_bytes(model, "bf16", positions=n, reuse=reuse)

        assert traffic(1, 0) == traffic(1, 1)
        if model.is_moe:
            assert traffic(128, 1) < traffic(128, 0.95) < traffic(128, 0) <= 128 * traffic(1, 0)
        else:
            assert traffic(128, 1) == traffic(128, 0)


@pytest.mark.parametrize("key", ["q08", "mistral-5-nano"])
def test_collectives_are_independent_of_memory_and_pay_for_topology(key):
    eff = EfficiencyParams()
    gpu = GPUS["RTXPRO6000_BW_WS"]
    assert link_cost(gpu, False, eff) == (0.65, 6e-6, 0.15)
    assert link_cost(GPUS["H100"], False, eff) == (0.65, 3e-6, 0.30)
    assert link_cost(gpu, True, eff) == (0.65, 12e-6, 0.075)

    def cost(e):
        return communication_breakdown(MODELS[key], 2, 2, 42, 4096, gpu, e)

    assert cost(eff) == cost(replace(eff, bw_eff=0.5))
    slower = cost(replace(eff, link_eff=0.35))
    assert slower.dense_tp > cost(eff).dense_tp
    assert slower.pp_boundary > cost(eff).pp_boundary


def test_interference_interpolates_times_not_rates():
    def seconds(interference):
        eff = EfficiencyParams(pd_interference=interference)
        result = compute_data(
            MODELS["q08"],
            (1, 1, 1),
            (1, 1, 1),
            8,
            1024,
            256,
            GPUS["H100"],
            0.9,
            4,
            "bf16",
            0,
            eff,
            eff,
        )
        return 8 / result.rps

    assert seconds(0) < seconds(0.5) < seconds(1)
    assert seconds(0.5) == pytest.approx((seconds(0) + seconds(1)) / 2)


def test_same_load_across_panels_and_legacy_scenario_round_trip():
    a = PlannerState(
        gpus=[GpuPool(1, "RTXPRO6000_BW_WS", 1)],
        models=[
            ModelAssignment(
                2,
                "mistral-5-nano",
                1,
                1,
                1,
                1,
                "mxfp4",
                execution_backend="auto",
                kv_precision="auto",
                recurrent_precision="auto",
            )
        ],
    )
    b = replace(
        a,
        gpus=[GpuPool(1, "RTXPRO6000_BW_WS", 2)],
        models=[replace(a.models[0], gpu_count=2, tp=2, prefill_tp=2)],
    )
    payload = serialize_scenario(a, b)
    restored, other = deserialize_scenario(payload)
    assert restored.prefill_efficiency == a.prefill_efficiency
    assert other.decode_efficiency == b.decode_efficiency
    series = _build_chart_payload(restored, other, user_target=50)["datasets"]
    assert [ds["data"][-1]["users"] for ds in series] == [278, 785]
    for ds in series:
        c = ds["comparison"]
        assert c["users"] == 278
        assert c["low"] < c["total"] < c["high"]
        assert c["total"] == next(p["total_tps"] for p in ds["data"] if p["users"] == 278)
    for panel in ("panel_a", "panel_b"):
        for setting in ("link_eff", "expert_reuse", "pd_interference"):
            del payload[panel][setting]
    old, old_b = deserialize_scenario(payload)
    assert old.pd_interference == 0
    prior = _build_chart_payload(old, old_b, user_target=50)["datasets"]
    assert [ds["data"][-1]["total_tps"] for ds in prior] == [3635, 10508]
    assert [max(p["users"] for p in ds["data"] if p["y"] >= 50) for ds in prior] == [14, 41]
