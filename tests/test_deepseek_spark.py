"""Regression coverage for Mia AI Lab's two different V4.1 EXL3 releases."""

from dataclasses import replace

import pytest

from calc import (
    EfficiencyParams,
    compute_memory,
    compute_prefill,
    model_gpu_flops,
    per_replica_token_kv_cache_bytes,
    resolve_execution,
    valid_strategies,
)
from data import GPUS, MODELS, default_artifact_id
from placement import resolve_deployment
from planner_service import add_model, change_artifact, plan_model_add
from presentation.charts import chart_decode, chart_user_pareto
from presentation.model_cards import get_model_info
from presentation.model_picker import FIT_TIGHT, picker_row
from presentation.reports import format_projection_report
from scenarios import deserialize_scenario, serialize_scenario
from state import GpuPool, PlannerState

KEY = "deepseek-v4.1-flash-1214"
SPARK = GPUS["DGX_SPARK"]


def pair(key=KEY):
    state = PlannerState(gpus=[GpuPool(901, "DGX_SPARK", 2)])
    add_model(state, key)
    return state, state.models[0]


@pytest.mark.parametrize(
    "key,revision,weights,pool,bpt",
    [
        (KEY, "deadcf390b3057d7d4b359ba26dc42fb9a071635", 212_843_367_044, 1_572_864, 1790),
        (
            "deepseek-v4.1-flash",
            "45ee5d0fd106c94a3d77f721e09cbb2f50e5a16b",
            210_580_703_416,
            1_048_576,
            2048,
        ),
    ],
)
def test_picker_assignment_report_and_round_trip(key, revision, weights, pool, bpt):
    base = MODELS[key]
    assert base.key == key and not base.hidden
    state = PlannerState(gpus=[GpuPool(901, "DGX_SPARK", 1)])
    assert plan_model_add(state, base) is None
    state.gpus[0].count = 2
    row = picker_row(state, base, None, True)
    assert row.fit == FIT_TIGHT and row.passes_fit
    assert "fits on 2" in row.fit_label and "EXL3" in row.precision_label
    assert row.weights_gb == pytest.approx(weights / 1e9)
    add_model(state, key)
    am = state.models[0]
    assert am.artifact_id.endswith(revision)
    assert base.spec_profile("dspark") is not None
    assert not am.model.available_spec_profiles and am.model.spec_profile("dspark") is None
    assert (am.gpu_count, am.tp, am.pp, am.dp) == (2, 2, 1, 1)
    assert am.model.weight_bytes(am.prec) == am.model.gpu_weight_bytes(am.prec) == weights
    assert am.model.system_ram_weight_bytes == am.model.host_weight_bytes(am.prec) == 0
    assert am.model.active_weight_bytes(am.prec) < weights
    assert model_gpu_flops(SPARK, am.model, am.prec) == pytest.approx(SPARK.bf16)
    info = get_model_info(state, am)
    assert info["runnable"] and info["strats"] == [(2, 1, 1)]
    assert info["max_slots"] == info["prefill_max_batch"] == 4
    mem = info["mem"]
    assert mem.weights == weights / 2
    assert mem.kv_reserved == mem.kv_budget == pool * bpt
    assert mem.weights + mem.profiled_non_kv + mem.kv_reserved <= mem.requested
    assert info["execution"].runtime == "TensorFold"
    report = format_projection_report(state, None)
    assert "202.758 GB FP8 tables on NVMe" in report
    assert "System RAM for Engram" not in report and "307.528 GB" not in report
    assert f"{pool:,} KV positions" in report and info["execution"].recipe_source in report
    replay, _ = deserialize_scenario(serialize_scenario(state, None))
    assert replay.models[0].artifact_id == am.artifact_id
    assert get_model_info(replay, replay.models[0])["mem"] == mem


def test_native_switch_cannot_reuse_tensorfold_residency_or_cache():
    state, am = pair()
    artifact = am.artifact_id
    native = default_artifact_id(MODELS[KEY], "mxfp4")
    assert native.endswith("1589ebaad349c28fa53ee02584ff0b48c1728522")
    change_artifact(state, am.uid, {"artifact_id": native})
    assert not get_model_info(state, am)["runnable"]
    assert am.model.host_weight_bytes(am.prec) == 202_758_032_400
    assert am.model.gpu_weight_bytes(am.prec) == 307_527_990_600
    assert per_replica_token_kv_cache_bytes(am.model, 1048576, am.prec, 1, 2) == 935_936_000
    change_artifact(state, am.uid, {"artifact_id": artifact})
    assert get_model_info(state, am)["runnable"]
    assert per_replica_token_kv_cache_bytes(am.model, 1048576, am.prec, 1, 2) == 1790 * 1048576
    large = PlannerState(gpus=[GpuPool(902, "B200", 2)])
    add_model(large, KEY)
    assert large.models[0].artifact_id == native


def test_tensorfold_admission_is_per_pair_with_replicated_pool_and_four_streams():
    state, am = pair()
    deployment = resolve_deployment(state)
    (series,) = chart_decode(state, [1, 4, 5], deployment=deployment)
    assert "EXL3" in series["label"]
    assert [point["y"] is not None for point in series["data"]] == [True, True, False]
    (curve,) = chart_user_pareto(state, deployment=deployment)
    assert curve["short_label"] == "DeepSeek V4.1 Flash 1214 · EXL3"
    assert curve["stream_limit"] == curve["data"][-1]["x"] == 4

    def fits(batch, tokens, dp=1):
        return (
            compute_prefill(
                am.model,
                2,
                1,
                batch,
                dp,
                128,
                SPARK,
                0.9,
                4,
                am.prec,
                EfficiencyParams(),
                kv_residency_seq_len=tokens,
            )
            is not None
        )

    assert fits(4, 393216)
    assert not fits(4, 393217)
    assert fits(1, 1048576)
    assert not fits(1, 1048577)
    assert not fits(2, 1048576)
    assert fits(8, 1024, 2)
    assert not fits(9, 1024, 2)


def test_paired_recipe_respects_runtime_hardware_and_memory_limits():
    state, am = pair()
    m = am.model
    for gpu, model in (
        (GPUS["B200"], m),
        (replace(SPARK, node_size=2), m),
        (SPARK, replace(m, serving_runtime="vllm")),
        (SPARK, replace(m, cache_precision="bf16")),
        (SPARK, replace(m, execution_backend="native")),
        (SPARK, replace(m, execution_backend="w4a16")),
    ):
        assert resolve_execution(gpu, model, am.prec).status == "unsupported"
        assert not valid_strategies(model, 2, gpu, 0.9, 4, am.prec)
    # Weights and runtime fit at 88%, but the preallocated KV pool cannot load.
    assert not valid_strategies(m, 2, SPARK, 0.88, 4, am.prec)
    assert compute_memory(m, 2, 1, SPARK, 0.88, 4, am.prec, EfficiencyParams()) is None
    state.mu = 0.88
    assert "fixed 2.82 GB TensorFold KV pool" in get_model_info(state, am)["issue"].detail
    state.models.clear()
    assert not picker_row(state, MODELS[KEY], None, True).passes_fit
