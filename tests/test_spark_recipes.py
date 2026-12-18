"""Published GB10 deployment alternatives use rank budgets, not package sizes."""

from dataclasses import replace

import pytest

from calc import (
    EfficiencyParams,
    compute_memory,
    compute_prefill,
    model_gpu_flops,
    resolve_execution,
    valid_strategies,
)
from data import GPUS, MODELS, artifact_options, configured_model, default_artifact_id
from data.deepseek_spark import (
    ERGO,
    FLASH_0731,
    FLASH_1214_SINGLE,
    GLM_53,
    GLM_FLASH_PAIR,
    GLM_FLASH_SINGLE,
    INKLING_2_SMALL,
)
from engine.inference.decode import _compute_decode_core
from engine.inference.memory import profiled_non_kv_bytes, spark_required_bytes
from placement import resolve_deployment
from planner_service import add_model, change_artifact, plan_model_add
from presentation.charts import chart_decode, chart_user_pareto
from presentation.model_cards import get_model_info
from presentation.reports import format_projection_report
from scenarios import deserialize_scenario, serialize_scenario
from state import GpuPool, PlannerState

GIB = 1 << 30
SPARK = GPUS["DGX_SPARK"]
CASES = (
    ("deepseek-v4.1-flash-1214", FLASH_1214_SINGLE, 1, 0.95, 4, 116_493_295_016),
    ("deepseek-v4-flash", FLASH_0731, 1, 0.94, 1, 106_816_685_560),
    ("glm53f", GLM_FLASH_SINGLE, 1, 0.95, 4, 103_886_386_676),
    ("inkling-2-small", INKLING_2_SMALL, 2, 0.90, 4, 205_205_749_976),
    ("glm53", GLM_53, 3, 0.90, 1, 292_737_786_480),
    ("amazon-ergo", ERGO, 4, 0.90, 4, 361_713_700_500),
)


def scenario(count, mu=0.90):
    return PlannerState(gpus=[GpuPool(901, "DGX_SPARK", count)], mu=mu)


def configured(key, recipe):
    return configured_model(key, recipe.profile.artifact_id, "auto", "auto", "auto")


@pytest.mark.parametrize("key,recipe,tp,mu,streams,package", CASES)
def test_published_placement_charts_report_and_replay(key, recipe, tp, mu, streams, package):
    base = MODELS[key]
    native = default_artifact_id(base, base.native_precision_key)
    choices = {row["key"] for row in artifact_options(base)}
    assert native in choices and recipe.profile.artifact_id in choices
    if base.native_precision_key != "mxfp4":
        assert "estimate:mxfp4" in choices
    state = scenario(tp, mu)
    add_model(state, key)
    (am,) = state.models
    assert state.mu == mu
    assert (am.gpu_count, am.tp, am.pp, am.dp) == (tp, tp, 1, 1)
    assert am.artifact_id == recipe.profile.artifact_id
    assert am.model.weight_bytes(am.prec) == package
    assert not am.model.available_spec_profiles
    assert model_gpu_flops(SPARK, am.model, am.prec) == pytest.approx(SPARK.bf16)
    info = get_model_info(state, am)
    assert info["runnable"] and info["strats"] == [(tp, 1, 1)]
    assert info["execution"].runtime == recipe.runtime
    assert info["max_slots"] == info["prefill_max_batch"] == streams
    mem = info["mem"]
    assert mem.weights * tp == info["weight_memory"].gpu_bytes
    assert mem.kv_reserved == mem.kv_budget == recipe.pool_bytes
    assert mem.weights + mem.profiled_non_kv + mem.kv_reserved <= mem.requested <= SPARK.mem * mu
    deployment = resolve_deployment(state)
    (series,) = chart_decode(state, [streams, streams + 1], deployment=deployment)
    assert "EXL3" in series["label"] and recipe.runtime in series["label"]
    assert "no draft speedup" in series["label"]
    assert [pt["y"] is not None for pt in series["data"]] == [True, False]
    (curve,) = chart_user_pareto(state, deployment=deployment)
    assert curve["data"][-1]["x"] == curve["stream_limit"] == streams
    report = format_projection_report(state, None)
    assert recipe.source in report and recipe.profile.captured_at in report
    assert recipe.runtime in report and recipe.requirements in report
    assert f"{mem.profiled_non_kv / 1e9:.2f} GB runtime and fixed state" in report
    assert f"{recipe.pool_tokens:,} KV positions" in report
    assert "System RAM for Engram" not in report
    replay, _ = deserialize_scenario(serialize_scenario(state, None))
    (restored,) = replay.models
    assert restored.artifact_id == am.artifact_id and replay.mu == mu
    assert get_model_info(replay, restored)["mem"] == mem
    change_artifact(state, am.uid, {"artifact_id": native})
    assert not am.model.spark_recipe and am.model.max_context_tokens == base.max_context_tokens
    assert am.model.gpu_weight_bytes(am.prec) == base.gpu_weight_bytes(am.prec)


@pytest.mark.parametrize("key,recipe,tp,mu,streams,package", CASES)
def test_topology_runtime_cap_and_request_limits(key, recipe, tp, mu, streams, package):
    model = configured(key, recipe)
    prec = recipe.profile.precision_key
    for incompatible in (
        replace(model, serving_runtime="vllm"),
        replace(model, runtime_version="unverified"),
        replace(model, cache_precision="bf16"),
        replace(model, recurrent_precision="bf16"),
        replace(model, execution_backend="native"),
        replace(model, execution_backend="w4a16"),
        replace(model, execution_backend="expanded"),
    ):
        assert resolve_execution(SPARK, incompatible, prec).status == "unsupported"
        assert not valid_strategies(incompatible, tp, SPARK, mu, 4, prec)
    assert not valid_strategies(model, tp, GPUS["B200"], mu, 4, prec)
    assert valid_strategies(model, 2 * tp, SPARK, mu, 4, prec) == [(tp, 1, 2)]
    assert not valid_strategies(model, tp - 1, SPARK, mu, 4, prec)
    eff = EfficiencyParams()
    assert compute_memory(model, tp + 1, 1, SPARK, mu, 4, prec, eff) is None
    assert compute_memory(model, tp, 2, SPARK, mu, 4, prec, eff) is None
    below = max(spark_required_bytes(recipe, 4) / SPARK.mem, recipe.min_utilization) - 1e-6
    assert not valid_strategies(model, tp, SPARK, below, 4, prec)
    assert compute_memory(model, tp, 1, SPARK, below, 4, prec, eff) is None
    if tp == 1:
        state = scenario(1)
        assert plan_model_add(state, MODELS[key]) is None and state.mu == 0.9
    for extra in (0, 1):
        prefill = compute_prefill(
            model,
            tp,
            1,
            1,
            1,
            128,
            SPARK,
            mu,
            4,
            prec,
            eff,
            kv_residency_seq_len=recipe.context + extra,
        )
        assert (prefill is None) == bool(extra)


def test_stock_inkling_paged_admission_reserves_full_reply_once_per_replica():
    m = configured("inkling-2-small", INKLING_2_SMALL)
    eff = EfficiencyParams()
    mem = compute_memory(m, 2, 1, SPARK, 0.9, 4, "mxfp4", eff)
    assert mem.kv_reserved == 8 * 4 * (64 + 8) * 2 * 1_048_576
    assert mem.profiled_non_kv == pytest.approx(
        profiled_non_kv_bytes(2, 4) + 1.03 * GIB + 4 * 40 * 1024 * 4 * 144
    )

    def decode(batch, prompt, reply):
        return _compute_decode_core(m, 2, 1, batch, 1, SPARK, 0.9, 4, "mxfp4", prompt, reply, eff)

    assert decode(4, 262_016, 128)
    assert not decode(4, 262_016, 129)
    assert decode(2, 524_160, 128)
    assert not decode(1, 524_160, 129)
    # Three streams can each reserve 341 pages. One more token rounds each to 342.
    assert decode(3, 341 * 1024 - 128, 128)
    assert not decode(3, 341 * 1024 - 128, 129)


def test_glm_flash_profiles_keep_their_own_load_and_paged_capacity():
    state = scenario(2)
    add_model(state, "glm53f")
    (am,) = state.models
    assert "nvidia/GLM-5.3-Flash-NVFP4" in am.artifact_id
    change_artifact(state, am.uid, {"artifact_id": GLM_FLASH_PAIR.profile.artifact_id})
    info = get_model_info(state, am)
    assert info["mem"].weights == 54.86 * GIB
    assert info["mem"].kv_reserved == 27.20 * GIB
    assert am.model.max_context_tokens == 1_048_576
    replay, _ = deserialize_scenario(serialize_scenario(state, None))
    assert replay.models[0].model.spark_recipe == GLM_FLASH_PAIR
    change_artifact(state, am.uid, {"artifact_id": GLM_FLASH_SINGLE.profile.artifact_id})
    assert not get_model_info(state, am)["runnable"]
    m = am.model
    assert m.max_context_tokens == 786_432
    mem = compute_memory(m, 1, 1, SPARK, 0.95, 4, "mxfp4", EfficiencyParams())
    assert mem.weights == 100.29 * GIB and mem.kv_reserved == 5.22 * GIB
    assert mem.kv_per_token == pytest.approx(5.22 * GIB / (1574 * 512))
    assert mem.profiled_non_kv == 4e9 + 4 * 638 * (1 << 20) + GIB


def test_rank_reserves_and_spark_specific_exceptions():
    m = configured("glm53", GLM_53)
    assert not any(
        tp == 3 for tp, _, _ in valid_strategies(MODELS["glm53"], 3, SPARK, 0.9, 4, "fp8")
    )
    mem = compute_memory(m, 3, 1, SPARK, 0.9, 4, "mxfp4", EfficiencyParams())
    assert mem.weights == 86 * GIB
    assert mem.kv_reserved == (166_576 + 1) * 39_072
    # The chosen cap can hold the working set, but the node would be below its floor.
    tight = replace(SPARK, mem=spark_required_bytes(GLM_53, 4) + 3 * GIB)
    assert not valid_strategies(m, 3, tight, 0.98, 4, "mxfp4")
    ergo = configured("amazon-ergo", ERGO)
    mem = compute_memory(ergo, 4, 1, SPARK, 0.9, 4, "mxfp4", EfficiencyParams())
    assert mem.weights == 86.36 * GIB and mem.kv_reserved == 11.29 * GIB
    assert mem.profiled_non_kv == pytest.approx(profiled_non_kv_bytes(4, 4) + (0.39 + 1.96) * GIB)
    flash = configured("deepseek-v4-flash", FLASH_0731)
    assert flash.moe_routed_experts == 216 and MODELS[flash.key].moe_routed_experts == 256
    assert not flash.tensorfold and FLASH_0731.runtime == "SparkInfer"
    assert FLASH_0731.pool_tokens == 439_622 and flash.max_context_tokens == 384_000
    single = configured("deepseek-v4.1-flash-1214", FLASH_1214_SINGLE)
    assert single.host_weight_bytes("mxfp4") == 0
    assert single.gpu_weight_bytes("mxfp4") == 107.6 * GIB
    assert "headless" in single.architecture_note and "spark-attic" in single.architecture_note


def test_sparkinfer_launcher_budget_and_incompatible_runtime_survive_replay():
    state = scenario(1, 0.98)
    add_model(state, "deepseek-v4-flash")
    (am,) = state.models
    assert get_model_info(state, am)["mem"].requested == 0.94 * SPARK.mem
    assert state.mu == 0.98
    change_artifact(state, am.uid, {"artifact_id": am.artifact_id, "serving_runtime": "vllm"})
    replay, _ = deserialize_scenario(serialize_scenario(state, None))
    (restored,) = replay.models
    assert restored.serving_runtime == "vllm"
    issue = get_model_info(replay, restored)["issue"]
    assert issue.label == "unsupported" and "SparkInfer" in issue.detail
    assert not resolve_deployment(replay).decode


def test_native_auto_draft_choice_is_dormant_on_spark_recipe():
    state = scenario(4)
    add_model(state, "amazon-ergo")
    (am,) = state.models
    am.spec_method = "dspark"
    am.spec_k = 0
    (curve,) = chart_user_pareto(state, deployment=resolve_deployment(state))
    assert curve["spec_method"] == "off" and not curve["spec_auto"]
    assert am.spec_method == "dspark"
    assert get_model_info(state, am)["spec"] is None
