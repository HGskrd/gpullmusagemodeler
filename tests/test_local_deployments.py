"""One-device resident recipes and explicitly non-simulated SSD configurations."""

from dataclasses import replace

import pytest

from calc import (
    EfficiencyParams,
    _compute_decode_core,
    compute_memory,
    compute_prefill,
    kv_cache_bytes_for_sequence,
    resolve_execution,
    valid_strategies,
)
from data import GPUS, MODELS, configured_model, default_artifact_id
from data.artifacts import artifact_profiles
from data.local_deployments import (
    GPT_METAL,
    LAGUNA_DRAFT,
    LAGUNA_GGUF,
    LAGUNA_NVFP4,
    LFM_Q4,
    QWEN_RTX,
    QWEN_SPARK,
    conditional_setup,
    setup_references,
)
from engine.inference.geometry import attention_kv_read_bytes_for_sequence
from placement import resolve_deployment
from planner_service import add_model, set_model_spec
from presentation.charts import chart_decode
from presentation.model_cards import get_model_info
from presentation.model_picker import picker_row
from presentation.reports import format_projection_report
from scenarios import deserialize_scenario, serialize_scenario
from state import GpuPool, PlannerState

QWEN = "qwen38-flash-next"
GPT = "gpt-oss-120b"
LAGUNA = "laguna-s-2-1"
MAC = "MAC_STUDIO_M4_MAX"
RTX = "RTXPRO6000_BW_WS"
SPARK = "DGX_SPARK"


@pytest.mark.parametrize(
    "key,device,recipe,resident,host,slots",
    [
        (QWEN, RTX, QWEN_RTX, 76_922_648_536, 28_800_138_244, 16),
        (QWEN, "RTXPRO6000_BSE", QWEN_RTX, 76_922_648_536, 28_800_138_244, 16),
        (QWEN, SPARK, QWEN_SPARK, 105_722_786_780, 0, 8),
        (GPT, "MAC_STUDIO_M5_MAX", GPT_METAL, 65_238_253_568, 0, 1),
        (LAGUNA, MAC, LAGUNA_GGUF, 96_031_829_760, 0, 1),
    ],
)
def test_resident_recipe_from_picker_through_report_and_replay(
    key, device, recipe, resident, host, slots
):
    state = PlannerState(gpus=[GpuPool(901, device, 1)])
    row = picker_row(state, MODELS[key], None, True)
    assert row.passes_fit and recipe.profile.label in row.precision_label
    assert row.weights_gb == pytest.approx(resident / 1e9)
    add_model(state, key)
    am = state.models[0]
    assert am.artifact_id == recipe.profile.artifact_id
    assert (am.gpu_count, am.tp, am.pp, am.dp) == (1, 1, 1, 1)
    assert not am.model.available_spec_profiles
    info = get_model_info(state, am)
    assert info["runnable"] and info["mem"].weights == resident
    assert info["weight_memory"].host_bytes == host
    assert info["execution"].recipe_source == recipe.source
    assert info["max_slots"] == info["prefill_max_batch"] == slots
    (series,) = chart_decode(state, [slots, slots + 1], deployment=resolve_deployment(state))
    assert [point["y"] is not None for point in series["data"]] == [True, False]
    report = format_projection_report(state, None)
    assert recipe.description in report and f"{resident / 1e9:.3f} GB" in report
    assert recipe.source in report
    replay, _ = deserialize_scenario(serialize_scenario(state, None))
    assert replay.models[0].artifact_id == am.artifact_id
    assert get_model_info(replay, replay.models[0])["mem"] == info["mem"]


@pytest.mark.parametrize(
    "key,device,recipe",
    [
        (QWEN, RTX, QWEN_RTX),
        (QWEN, SPARK, QWEN_SPARK),
        (GPT, MAC, GPT_METAL),
        (LAGUNA, MAC, LAGUNA_GGUF),
        (LAGUNA, SPARK, LAGUNA_GGUF),
    ],
)
def test_local_recipes_reject_wrong_device_backend_runtime_cache_and_sharding(key, device, recipe):
    gpu = GPUS[device]
    prec = recipe.profile.precision_key
    model = configured_model(key, recipe.profile.artifact_id, "auto", "auto", "auto")
    assert valid_strategies(model, 2, gpu, 0.9, 4, prec) == [(1, 1, 2)]
    for g, m in (
        (GPUS["H100"], model),
        (GPUS["MAC_STUDIO_M4_MAX_64"], model),
        (gpu, replace(model, execution_backend="native")),
        (gpu, replace(model, execution_backend="expanded")),
        (gpu, replace(model, serving_runtime="sglang")),
        (gpu, replace(model, runtime_version="unknown")),
        (gpu, replace(model, cache_precision="bf16")),
    ):
        assert resolve_execution(g, m, prec).status == "unsupported"
        assert not valid_strategies(m, 2, g, 0.9, 4, prec)
        assert compute_memory(m, 1, 1, g, 0.9, 4, prec, EfficiencyParams()) is None


def test_fp4_local_scale_repacking_host_placement_and_aggregate_cache():
    rtx = configured_model(
        QWEN, QWEN_RTX.profile.artifact_id, "auto", "fp8", "auto", "vllm", "release-10152026"
    )
    spark = configured_model(QWEN, QWEN_SPARK.profile.artifact_id, "auto", "fp8", "auto")
    gpu = GPUS[RTX]
    for m in (rtx, spark):
        weights = m.weight_memory("nvfp4")
        assert weights.checkpoint_bytes == 102_138_950_916
        assert weights.repacking_bytes == 3_583_835_864
        assert weights.gpu_bytes + weights.host_bytes == 105_722_786_780
        assert m.max_context_tokens == 262_144
    assert not valid_strategies(rtx, 1, GPUS[SPARK], 0.9, 4, "nvfp4")
    assert not valid_strategies(spark, 1, gpu, 0.9, 4, "nvfp4")
    assert not valid_strategies(rtx, 1, replace(gpu, system_memory_gb=24), 0.9, 4, "nvfp4")
    assert not valid_strategies(spark, 1, GPUS[SPARK], 0.85, 4, "nvfp4")
    assert not valid_strategies(rtx, 1, gpu, 0.82, 4, "nvfp4")

    def fits(batch, tokens, mu):
        return (
            compute_prefill(
                rtx,
                1,
                1,
                batch,
                1,
                128,
                gpu,
                mu,
                4,
                "nvfp4",
                EfficiencyParams(),
                kv_residency_seq_len=tokens,
            )
            is not None
        )

    assert fits(4, 212_500, 0.975)
    assert not fits(4, 212_501, 0.975)
    assert not fits(4, 212_500, 0.9)
    assert not fits(1, 262_145, 0.975)


def test_openai_metal_reserves_full_fp32_cache_but_reads_sliding_windows():
    native = default_artifact_id(MODELS[GPT], "mxfp4")
    assert native != GPT_METAL.profile.artifact_id
    assert native.endswith(GPT_METAL.profile.source_revision)
    metal = configured_model(GPT, GPT_METAL.profile.artifact_id, "auto", "auto", "auto")
    base = configured_model(GPT, native, "auto", "auto", "auto")
    assert kv_cache_bytes_for_sequence(metal, 131_072, "mxfp4") == 36 * 131_072 * 2 * 8 * 64 * 4
    assert (
        attention_kv_read_bytes_for_sequence(metal, 4096, "mxfp4")
        == 18 * (4096 + 128) * 2 * 8 * 64 * 4
    )
    assert kv_cache_bytes_for_sequence(base, 4096, "mxfp4") == 18 * (4096 + 128) * 2 * 8 * 64 * 2
    assert resolve_execution(GPUS[MAC], base, "mxfp4").status == "unsupported"


def test_ollama_context_budget_includes_the_whole_generated_response():
    gguf = configured_model(LAGUNA, LAGUNA_GGUF.profile.artifact_id, "auto", "auto", "auto")
    assert gguf.max_context_tokens == 262_144 < MODELS[LAGUNA].max_context_tokens
    assert kv_cache_bytes_for_sequence(gguf, 4096, "mxfp4") == 48 * 4096 * 2 * 8 * 128 * 2

    # At the default 90% cap, 74k fits but 78k does not. Averaging the
    # 8k response over its lifetime would incorrectly admit the latter.
    def decode(output):
        return _compute_decode_core(
            gguf, 1, 1, 1, 1, GPUS[MAC], 0.9, 4, "mxfp4", 70_000, output, EfficiencyParams()
        )

    assert decode(4_000) is not None
    assert decode(8_000) is None


@pytest.mark.parametrize(
    "key,device,size,context,requirement",
    [
        ("deepseek-v4-pro", MAC, 464_627_334_560, 32768, "--nothink"),
        ("hy4-flash", "MAC_STUDIO_M5_MAX", 168_347_133_632, 262144, "105.5 GiB"),
        ("hy4-flash", SPARK, 162_509_777_248, 196608, "--lazy-mode on"),
        (QWEN, SPARK, 102_192_011_716, 262144, "VLLM_PLE_TABLE_MEMORY=disk"),
        ("amazon-ergo", SPARK, 368_112_467_968, 8192, "--ssd-streaming"),
    ],
)
def test_disk_references_are_hardware_specific_and_never_resident_artifacts(
    key, device, size, context, requirement
):
    setup = conditional_setup(key, GPUS[device])
    assert setup and setup.context == context and setup.checkpoint_bytes == size
    assert requirement in setup.description and "unmodeled" in setup.description
    assert "/main/" not in setup.source and "/main/" not in setup.artifact_url
    assert conditional_setup(key, GPUS[RTX]) is None
    assert conditional_setup(key, GPUS["MAC_STUDIO_M5_MAX_64"]) is None
    assert all(p.total_weight_bytes != size for p in artifact_profiles(key))


def test_laguna_pinned_nvfp4_uses_its_own_dflash_and_stream_limits():
    state = PlannerState(gpus=[GpuPool(901, SPARK, 1)])
    add_model(state, LAGUNA)
    am = state.models[0]
    assert am.artifact_id == LAGUNA_NVFP4.profile.artifact_id
    assert am.model.max_context_tokens == 262_144
    assert get_model_info(state, am)["mem"].weights == 99_697_287_856
    assert resolve_execution(GPUS[MAC], am.model, am.prec).status == "unsupported"
    assert resolve_execution(GPUS["H100"], am.model, am.prec).status == "unsupported"
    assert (
        resolve_execution(GPUS[SPARK], replace(am.model, serving_runtime="sglang"), am.prec).status
        == "unsupported"
    )
    (draft,) = am.model.available_spec_profiles
    assert draft.source == LAGUNA_DRAFT and draft.default_k == 7
    assert draft.source != MODELS[LAGUNA].available_spec_profiles[0].source
    set_model_spec(state, am.uid, "dflash", 7)
    replay, _ = deserialize_scenario(serialize_scenario(state, None))
    restored = replay.models[0]
    assert restored.model.spec_profile(restored.spec_method).source == LAGUNA_DRAFT
    assert get_model_info(replay, restored)["mem"].weights == 99_697_287_856 + 2_229_955_584


def test_lfm_q4_file_is_selectable_without_overriding_the_native_release():
    key = "lfm2.5-2.6b"
    state = PlannerState(gpus=[GpuPool(901, "RTX3060_12", 1)])
    assert picker_row(state, MODELS[key], None, True).precision_label == "BF16"
    add_model(state, key, artifact_id=LFM_Q4.profile.artifact_id)
    am = state.models[0]
    assert not am.model.available_spec_profiles
    info = get_model_info(state, am)
    assert info["max_slots"] == 1 and info["mem"].weights == 1_674_455_040
    assert info["execution"].runtime == "llama.cpp"
    assert (
        resolve_execution(
            GPUS["RTX3060_12"], replace(am.model, serving_runtime="vllm"), am.prec
        ).status
        == "unsupported"
    )


def test_glm_flash_distinguishes_the_discrete_launchers_from_spark():
    assert not setup_references("glm53f", GPUS[RTX], 1)
    nvidia, tensorfold = setup_references("glm53f", GPUS[RTX], 2)
    assert "98.5%" in nvidia.description and "RTX" in tensorfold.label
    assert "175.64" in tensorfold.description
    (spark,) = setup_references("glm53f", GPUS[SPARK], 2)
    assert spark.context == 500_000 and "87%" in spark.description
    assert spark.artifact_url == nvidia.artifact_url
