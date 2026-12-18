"""Deployment-level checks for the 2026-12-18 speech artifact review."""

from dataclasses import replace

import pytest

from calc import (
    compute_memory,
    compute_realtime_capacity,
    compute_realtime_max_users,
    model_gpu_flops,
    resolve_execution,
    speech_chunk_work,
    valid_strategies,
)
from data import GPUS, MODELS, artifact_options
from data.asr_artifacts import (
    JAIS_AWQ,
    JAIS_FP8,
    NEMO_IQ4,
    NEMO_OFFLOAD,
    TRANSCRIBE,
    nemo_memory_hint,
)
from domain.efficiency import EfficiencyParams
from engine.inference.memory import speech_pool_bytes
from engine.placement.formats import auto_configured_model
from planner_service import add_model, deserialize_scenario, set_model_artifact
from presentation.charts import chart_asr_quality
from presentation.model_cards import get_model_info
from presentation.reports import format_projection_report
from scenarios import serialize_scenario
from state import GpuPool, PlannerState

SINGLE = (1, 1, 1)
EFF = EfficiencyParams()


@pytest.mark.parametrize("gpu", ["RTX3090", "RTX4090"])
def test_mimo_loader_retains_tokenizer_without_charging_every_decoder_read(gpu):
    model = auto_configured_model(MODELS["mimo-v2.5-asr"], "bf16")
    assert not model.is_streaming_asr
    work = speech_chunk_work(model, "bf16")
    assert work.scratch_bytes == 1_208_614_912
    assert work.decode.weight_bytes == 2 * 7_622_619_136 * 10
    assert model.gpu_weight_bytes("bf16") == 18_628_774_444
    assert not valid_strategies(model, 2, GPUS[gpu], 0.90, 4, "bf16")
    assert compute_realtime_max_users(model, SINGLE, GPUS[gpu], 0.9, 4, "bf16", EFF) == 0
    assert compute_realtime_max_users(model, SINGLE, GPUS[gpu], 0.9, 1, "bf16", EFF) > 0
    converted = auto_configured_model(MODELS[model.key], "fp8")
    assert converted.gpu_weight_bytes("fp8") == 8_018_587_648 + 2_591_599_148
    assert converted.weight_memory("fp8").repacking_bytes == 0


@pytest.mark.parametrize("gpu", ["RTX3090", "RTX4090"])
def test_nemo_24gb_recipe_respects_runtime_cap_and_fixed_pool(gpu):
    model = auto_configured_model(MODELS[TRANSCRIBE], "mxfp4")
    assert model.quantization_profile("mxfp4") is NEMO_IQ4
    assert model.weight_bytes("mxfp4") == 20_352_805_856 + 1_670_410_080
    assert model.max_context_tokens == 32_768
    assert model.weight_precision_display("mxfp4") == "IQ4_NL"
    assert resolve_execution(GPUS[gpu], model, "mxfp4").runtime == "NeMo-Speech.cpp"
    assert model_gpu_flops(GPUS[gpu], model, "mxfp4") == pytest.approx(GPUS[gpu].bf16)
    assert speech_pool_bytes(model, "mxfp4") == 32_768 * 6144 + 4 * (48_234_496 + 847_872)
    work = speech_chunk_work(model, "mxfp4")
    assert work.encoder.weight_bytes == 1_670_410_080
    assert work.context_positions == 375 + 180
    assert work.decode.weight_bytes == 180 * (20_352_805_856 - 16_523_329_536 * 122 / 128)
    assert not valid_strategies(model, 2, GPUS[gpu], 0.9, 0, "mxfp4")
    assert compute_memory(model, 1, 1, GPUS[gpu], 0.97, 1, "mxfp4", EFF) is None
    # Conditional examples only. NVIDIA did not measure the planner's runtime reserve.
    assert compute_realtime_max_users(model, SINGLE, GPUS[gpu], 0.98, 1, "mxfp4", EFF) == 2
    assert compute_realtime_max_users(model, SINGLE, GPUS[gpu], 0.98, 0, "mxfp4", EFF) == 4


def test_nemo_gguf_assignment_chart_and_scenario_replay():
    state = PlannerState(gpus=[GpuPool(1, "A100_40", 1)])
    add_model(state, TRANSCRIBE)
    assert (state.mu, state.profiled_non_kv_gb) == (0.9, 4)
    restored, _ = deserialize_scenario(serialize_scenario(state, None))
    am = restored.models[0]
    assert am.artifact_id == NEMO_IQ4.artifact_id
    assert get_model_info(restored, am)["realtime"]["max_users"] == 4
    assert (
        compute_realtime_capacity(am.model, SINGLE, 5, GPUS["A100_40"], 0.9, 4, am.prec, EFF)
        is None
    )
    assert (
        compute_realtime_max_users(am.model, (1, 1, 2), GPUS["A100_40"], 0.9, 4, am.prec, EFF) == 8
    )
    point = chart_asr_quality(restored)[0]["data"][0]
    assert "BF16 reference" in point["language"] and point["max_users"] == 4
    report = format_projection_report(restored, None)
    assert "NeMo-Speech.cpp" in report and "32,768" in report and "MTP off" in report
    long_clip = replace(
        am.model, realtime_profile=replace(am.model.realtime_profile, audio_chunk_seconds=1741)
    )
    assert (
        compute_realtime_capacity(long_clip, SINGLE, 1, GPUS["H200"], 0.9, 4, am.prec, EFF) is None
    )
    for changes in (
        {"cache_precision": "fp8"},
        {"serving_runtime": "vllm"},
        {"execution_backend": "native"},
        {"recurrent_precision": "bf16"},
    ):
        m = replace(am.model, **changes)
        assert not valid_strategies(m, 1, GPUS["A100_40"], 0.9, 4, am.prec)


@pytest.mark.parametrize(
    "gb,blocks,host", [(8, 53, 17_241_735_168), (12, 40, 12_212_895_744), (16, 28, 8_620_867_584)]
)
def test_nemo_offload_examples_do_not_claim_gpu_only_capacity(gb, blocks, host):
    assert NEMO_OFFLOAD[gb] == (blocks, host)
    note = nemo_memory_hint(gb)
    assert f"n_cpu_moe {blocks}" in note and "encoder_ahead_seconds 600" in note
    model = auto_configured_model(MODELS[TRANSCRIBE], "mxfp4")
    gpu = replace(GPUS["RTX3090"], mem=gb * 1e9)
    assert compute_realtime_max_users(model, SINGLE, gpu, 0.9, 4, "mxfp4", EFF) == 0


@pytest.mark.parametrize("backend", ["legacy", "auto", "w4a16", "native", "expanded"])
def test_modelopt_transcribe_requires_blackwell_without_generic_fallback(backend):
    model = replace(MODELS[TRANSCRIBE], execution_backend=backend)
    assert resolve_execution(GPUS["A100_40"], model, "nvfp4").status == "unsupported"
    assert resolve_execution(GPUS["H100"], model, "nvfp4").status == "unsupported"
    assert not valid_strategies(model, 1, GPUS["A100_40"], 0.9, 4, "nvfp4")
    if backend in {"legacy", "auto", "native"}:
        assert resolve_execution(GPUS["B200"], model, "nvfp4").path == "native"
        assert valid_strategies(model, 1, GPUS["DGX_SPARK"], 0.9, 4, "nvfp4")


@pytest.mark.parametrize(
    "text,audio,size",
    [
        ("inkling", "inkling-asr", 592_005_369_312),
        ("inkling-small-preview", "inkling-small-asr", 170_733_074_592),
    ],
)
def test_inkling_shares_pinned_storage_but_keeps_distinct_workloads(text, audio, size):
    assert MODELS[text].realtime_profile is None and MODELS[audio].is_asr_model
    assert MODELS[text].quantization_profile("nvfp4") is MODELS[audio].quantization_profile("nvfp4")
    native = auto_configured_model(MODELS[audio], "nvfp4")
    assert resolve_execution(GPUS["B200"], native, "nvfp4").path == "native"
    assert resolve_execution(GPUS["A100_40"], native, "nvfp4").status == "unsupported"
    assert (
        resolve_execution(GPUS["B200"], replace(native, serving_runtime="mlx"), "nvfp4").status
        == "unsupported"
    )
    for key in (text, audio):
        model = auto_configured_model(MODELS[key], "nvfp4")
        assert model.weight_bytes("nvfp4") == size
        assert not valid_strategies(model, 1, GPUS["B200"], 0.9, 4, "nvfp4")
        assert any(row["checkpoint_bytes"] == size for row in artifact_options(model))
        estimate = auto_configured_model(MODELS[key], "nvfp4", "estimate:nvfp4")
        assert estimate.quantization_profile("nvfp4") is None
        assert estimate.weight_bytes("nvfp4") < size


def test_jais_uses_ifm_artifact_specific_wer_and_keeps_encoder_bf16():
    state = PlannerState(gpus=[GpuPool(1, "RTX3060_12", 1)])
    add_model(state, "jais-asr")
    am = state.models[0]
    assert am.artifact_id == JAIS_AWQ.artifact_id
    assert am.model.weight_bytes(am.prec) == 5_832_824_712
    assert speech_chunk_work(am.model, am.prec).encoder.weight_bytes == 2 * 659_732_864
    assert chart_asr_quality(state)[0]["data"][0]["wer"] == 24.02
    assert am.model.weight_precision_display(am.prec) == "INT4 AWQ"
    assert resolve_execution(state.gpus[0].gpu, am.model, am.prec).path == "w4a16"
    set_model_artifact(state, am.uid, JAIS_FP8.artifact_id)
    assert am.model.weight_bytes(am.prec) == 7_661_705_888
    assert not get_model_info(state, am)["runnable"]
    state.gpus[0].gpu_type = "H100"
    point = chart_asr_quality(state)[0]["data"][0]
    assert point["wer"] == 22.91 and "IFM/Jais-ASR-FP8" in point["source"]
