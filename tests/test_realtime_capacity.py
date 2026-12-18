import copy
import unittest
from dataclasses import replace

import pytest

from calc import (
    compute_realtime_capacity,
    compute_realtime_max_users,
    get_decode_bs,
    linear_attention_state_bytes,
    speech_chunk_work,
)
from data import ASR_WER_PLACEHOLDER, DIST_PRESETS, GPUS, MODELS, PUBLISHED_ASR_WER
from domain.efficiency import EfficiencyParams
from engine.economics import compute_revenue_projection
from engine.market.capacity import native_deployment_capacity
from engine.placement.formats import auto_configured_model
from placement import resolve_deployment, retune_models
from planner_service import add_model, deserialize_scenario, set_model_spec
from presentation.charts import (
    chart_aggregate,
    chart_asr_quality,
    chart_data_processing,
    chart_embedding_quality,
    chart_realtime_capacity,
    chart_user_experience,
    chart_user_pareto,
    embedding_quality_axis_range,
)
from presentation.model_cards import get_model_info
from presentation.reports import format_projection_report
from scenarios import serialize_scenario
from state import (
    VISIBLE_PLOT_MODES,
    GpuPool,
    ModelAssignment,
    PlannerState,
    Project,
    normalize_plot_mode,
)


class RealtimeCapacityTests(unittest.TestCase):
    def _state(self) -> PlannerState:
        state = PlannerState(
            gpus=[GpuPool(1, "H100", 1, cost_per_gpu_hour=1.0)],
            models=[ModelAssignment(2, "voxtral-realtime-mini-4b", 1, 1, 1, 1, "bf16")],
        )
        retune_models(state, preserve_existing=False)
        return state

    def test_voxtral_realtime_capacity_ignores_use_case_distribution(self):
        state = self._state()
        am = state.models[0]
        gpu = state.gpus[0].gpu
        model = MODELS[am.model_key]

        base = compute_realtime_capacity(
            model,
            (am.tp, am.pp, am.dp),
            8,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.decode_efficiency,
        )

        state.in_dist = copy.deepcopy(DIST_PRESETS["Long doc"]["in"])
        state.out_dist = copy.deepcopy(DIST_PRESETS["Long doc"]["out"])
        shifted = compute_realtime_capacity(
            model,
            (am.tp, am.pp, am.dp),
            8,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.decode_efficiency,
        )

        self.assertIsNotNone(base)
        self.assertIsNotNone(shifted)
        self.assertEqual(base.realtime_factor, shifted.realtime_factor)
        self.assertEqual(base.max_slots, shifted.max_slots)

    def test_realtime_chart_reports_concurrent_stream_capacity(self):
        state = self._state()

        datasets = chart_realtime_capacity(state, [1, 8, 16])

        self.assertEqual(len(datasets), 1)
        self.assertEqual(datasets[0]["hardware"], "1× H100 80GB SXM")
        point = datasets[0]["data"][1]
        self.assertEqual(point["users"], 8)
        self.assertGreater(point["required_tps"], 0.0)
        self.assertIn("max_users", point)

    def test_user_pareto_excludes_asr_models(self):
        text_only = PlannerState(
            gpus=[GpuPool(1, "H100", 2, cost_per_gpu_hour=1.0)],
            models=[ModelAssignment(3, "q08", 1, 1, 1, 1, "bf16")],
        )
        mixed = PlannerState(
            gpus=[GpuPool(1, "H100", 2, cost_per_gpu_hour=1.0)],
            models=[
                ModelAssignment(2, "voxtral-realtime-mini-4b", 1, 1, 1, 1, "bf16"),
                ModelAssignment(3, "q08", 1, 1, 1, 1, "bf16"),
            ],
        )
        retune_models(text_only, preserve_existing=False)
        retune_models(mixed, preserve_existing=False)

        mixed_deployment = resolve_deployment(mixed)
        batch_sizes = get_decode_bs([mixed], deployments=[mixed_deployment])
        datasets = chart_user_pareto(mixed, batch_sizes, deployment=mixed_deployment)
        labels = [dataset["label"] for dataset in datasets]

        self.assertEqual(
            batch_sizes,
            get_decode_bs([text_only], deployments=[resolve_deployment(text_only)]),
        )
        self.assertEqual(len(datasets), 1)
        self.assertEqual(datasets[0]["hardware"], "1× H100 80GB SXM")
        self.assertTrue(any("Qwen 3.5 0.8B" in label for label in labels))
        self.assertFalse(any("Voxtral" in label for label in labels))

    def test_visible_asr_view_is_quality_max_streams_plot(self):
        visible_modes = [mode for mode, _label in VISIBLE_PLOT_MODES]

        self.assertNotIn("realtime", visible_modes)
        self.assertIn("asrquality", visible_modes)
        self.assertEqual(normalize_plot_mode("realtime"), "asrquality")

    def test_visible_embedding_view_is_quality_plot_only(self):
        visible_modes = [mode for mode, _label in VISIBLE_PLOT_MODES]

        self.assertNotIn("embedding", visible_modes)
        self.assertIn("embedquality", visible_modes)
        self.assertEqual(normalize_plot_mode("embedding"), "embedquality")

    def test_asr_quality_chart_uses_sourced_wer_points(self):
        new_asr_models = [
            "gemma-4-e2b-asr",
            "gemma-4-e4b-asr",
            "gemma-4-12b-unified-asr",
            "microsoft-vibevoice-asr-streaming-1.5b",
            "microsoft-vibevoice-asr-streaming-7b",
            "nvidia-nemotron-speech-streaming-0.6b",
            "nvidia-nemotron-3.5-asr-streaming-0.6b",
            "nvidia-parakeet-unified-0.6b",
            "nvidia-parakeet-realtime-eou-120m",
            "nvidia-multitalker-parakeet-streaming-0.6b",
            "kyutai-stt-1b-en-fr",
            "kyutai-stt-2.6b-en",
            "moonshine-streaming-tiny",
            "moonshine-streaming-small",
            "moonshine-streaming-medium",
            "fun-asr-nano-2512",
            "nvidia-parakeet-tdt-0.6b-v3",
        ]
        state = PlannerState(
            gpus=[GpuPool(1, "H100", 2, cost_per_gpu_hour=1.0)],
            models=[
                ModelAssignment(2, "voxtral-realtime-mini-4b", 1, 1, 1, 1, "bf16"),
                ModelAssignment(3, "mimo-v2.5-asr", 1, 1, 1, 1, "bf16"),
                *[
                    ModelAssignment(10 + idx, key, 1, 1, 1, 1, "bf16")
                    for idx, key in enumerate(new_asr_models)
                ],
            ],
        )
        retune_models(state, preserve_existing=False)

        datasets = chart_asr_quality(state)

        self.assertEqual(
            ASR_WER_PLACEHOLDER,
            frozenset(
                {
                    "kyutai-stt-1b-en-fr",
                    "fun-asr-nano-2512",
                }
            ),
        )
        self.assertEqual(PUBLISHED_ASR_WER["voxtral-realtime-mini-4b"]["en"], 4.90)
        self.assertEqual(PUBLISHED_ASR_WER["voxtral-realtime-mini-4b"]["fr_covost"], 9.68)
        self.assertEqual(PUBLISHED_ASR_WER["voxtral-realtime-mini-4b"]["fr_fleurs"], 8.44)
        self.assertEqual(PUBLISHED_ASR_WER["voxtral-realtime-mini-4b"]["fr_mls"], 5.64)
        self.assertEqual(PUBLISHED_ASR_WER["mimo-v2.5-asr"]["en"], 5.73)
        self.assertNotIn("fr_covost", PUBLISHED_ASR_WER["mimo-v2.5-asr"])
        self.assertEqual(
            PUBLISHED_ASR_WER["microsoft-vibevoice-asr-streaming-1.5b"]["en_ami_ihm"],
            22.85,
        )
        self.assertEqual(PUBLISHED_ASR_WER["microsoft-vibevoice-asr-streaming-7b"]["en"], 8.44)
        self.assertEqual(
            PUBLISHED_ASR_WER["microsoft-vibevoice-asr-streaming-7b"]["en_ami_ihm"], 19.83
        )
        self.assertEqual(PUBLISHED_ASR_WER["microsoft-vibevoice-asr-streaming-7b"]["fr_mlc"], 16.42)
        self.assertEqual(PUBLISHED_ASR_WER["gemma-4-e2b-asr"]["en"], 8.0)
        self.assertEqual(PUBLISHED_ASR_WER["gemma-4-e2b-asr"]["fr_fleurs"], 10.1)
        self.assertEqual(PUBLISHED_ASR_WER["gemma-4-e4b-asr"]["en"], 6.5)
        self.assertEqual(PUBLISHED_ASR_WER["gemma-4-e4b-asr"]["fr_fleurs"], 8.0)
        self.assertEqual(PUBLISHED_ASR_WER["gemma-4-12b-unified-asr"]["en"], 6.3)
        self.assertEqual(PUBLISHED_ASR_WER["gemma-4-12b-unified-asr"]["fr_fleurs"], 8.1)
        self.assertEqual(PUBLISHED_ASR_WER["nvidia-nemotron-3.5-asr-streaming-0.6b"]["en"], 7.99)
        self.assertEqual(
            PUBLISHED_ASR_WER["nvidia-nemotron-3.5-asr-streaming-0.6b"]["fr_fleurs"], 9.45
        )
        self.assertEqual(PUBLISHED_ASR_WER["nvidia-parakeet-tdt-0.6b-v3"]["fr_covost"], 6.38)
        self.assertEqual(PUBLISHED_ASR_WER["nvidia-parakeet-tdt-0.6b-v3"]["fr_fleurs"], 4.76)
        self.assertEqual(PUBLISHED_ASR_WER["nvidia-parakeet-tdt-0.6b-v3"]["fr_mls"], 5.12)
        self.assertEqual(PUBLISHED_ASR_WER["granite-4.0-1b-speech"]["fr_commonvoice"], 7.15)
        self.assertEqual(PUBLISHED_ASR_WER["moonshine-streaming-medium"]["en"], 6.65)

        seen_keys = {ds["_modelKey"] for ds in datasets}
        self.assertIn("voxtral-realtime-mini-4b", seen_keys)
        self.assertIn("mimo-v2.5-asr", seen_keys)
        for key in new_asr_models:
            self.assertIn(key, seen_keys)

        self.assertFalse(
            next(ds for ds in datasets if ds["_modelKey"] == "nvidia-parakeet-tdt-0.6b-v3")[
                "_asrStreaming"
            ]
        )
        self.assertTrue(
            next(
                ds for ds in datasets if ds["_modelKey"] == "nvidia-nemotron-speech-streaming-0.6b"
            )["_asrStreaming"]
        )
        self.assertTrue(
            next(
                ds for ds in datasets if ds["_modelKey"] == "nvidia-nemotron-3.5-asr-streaming-0.6b"
            )["_asrStreaming"]
        )
        for dataset in datasets:
            self.assertEqual(dataset["_placeholder"], dataset["_modelKey"] in ASR_WER_PLACEHOLDER)
            self.assertTrue(dataset["showLine"])
            for point in dataset["data"]:
                self.assertGreater(point["max_users"], 0)
                self.assertIn("language", point)
                self.assertIn("source", point)
                self.assertIn(point["asr_mode"], {"streaming", "non-streaming"})

    def test_asr_quality_chart_keeps_duplicate_two_wer_deployments(self):
        state = PlannerState(
            gpus=[
                GpuPool(1, "A10", 1, cost_per_gpu_hour=1.0),
                GpuPool(2, "H100", 1, cost_per_gpu_hour=1.0),
                GpuPool(3, "H200", 1, cost_per_gpu_hour=1.0),
            ],
            models=[
                ModelAssignment(2, "voxtral-realtime-mini-4b", 1, 1, 1, 1, "bf16"),
                ModelAssignment(3, "voxtral-realtime-mini-4b", 2, 1, 1, 1, "bf16"),
                ModelAssignment(4, "voxtral-realtime-mini-4b", 3, 1, 1, 1, "bf16"),
            ],
        )

        datasets = chart_asr_quality(state)

        self.assertEqual(len(datasets), 3)
        self.assertEqual(len({dataset["label"] for dataset in datasets}), 1)
        self.assertEqual(len({dataset["_seriesId"] for dataset in datasets}), 3)
        self.assertEqual(sum(len(dataset["data"]) for dataset in datasets), 12)
        wers = sorted({point["wer"] for dataset in datasets for point in dataset["data"]})
        self.assertEqual(wers, [4.9, 5.64, 8.44, 9.68])
        self.assertGreater(len({dataset["data"][0]["max_users"] for dataset in datasets}), 1)

    def test_embedding_quality_axis_range_tracks_visible_quality_points(self):
        state = PlannerState(
            gpus=[GpuPool(1, "H100", 2, cost_per_gpu_hour=1.0)],
            models=[
                ModelAssignment(2, "mxbai-embed-xsmall-v1", 1, 1, 1, 1, "bf16"),
                ModelAssignment(3, "denseon", 1, 1, 1, 1, "bf16"),
            ],
        )
        retune_models(state, preserve_existing=False)

        datasets = chart_embedding_quality(state)
        axis = embedding_quality_axis_range(datasets)
        points = [point for dataset in datasets for point in dataset["data"]]
        qualities = [point["quality"] for point in points]
        decontaminated_beir = [point["decontaminated_beir_quality"] for point in points]

        self.assertGreater(len(qualities), 1)
        self.assertIn(0.4280, qualities)
        self.assertIn(0.5771, qualities)
        self.assertIn(None, decontaminated_beir)
        self.assertIn(0.5771, decontaminated_beir)
        self.assertTrue(any(point["uses_decontaminated_beir"] for point in points))
        self.assertTrue(any(not point["uses_decontaminated_beir"] for point in points))
        self.assertLess(axis["y_min"], min(qualities))
        self.assertGreater(axis["y_max"], max(qualities))
        self.assertGreater(axis["y_min"], 0.0)
        self.assertLess(axis["y_max"], 1.0)

    def test_realtime_models_do_not_enter_use_case_projection_supply(self):
        state = self._state()
        state.projects = [
            Project(
                3,
                "Easy classification",
                difficulty=0.10,
                tokens_day=10_000_000,
                wtp_per_m=1.0,
                min_success_rate=0.80,
                quality_floor=0.0,
            )
        ]

        projection = compute_revenue_projection(state)

        self.assertFalse(projection["has_supply"])
        self.assertEqual(projection["models"], [])


_H100 = (GPUS["H100"], 0.9, 4, "bf16", EfficiencyParams())
_SINGLE = (1, 1, 1)
_NEMOTRON = "nvidia-nemotron-3.5-asr-streaming-0.6b"


@pytest.mark.parametrize("key", [key for key, model in MODELS.items() if model.is_asr_model])
def test_every_asr_model_has_audio_work_and_a_tight_capacity_boundary(key):
    model = auto_configured_model(MODELS[key], "bf16")
    profile = model.realtime_profile
    assert profile.audio_chunk_seconds > 0
    work = speech_chunk_work(model, "bf16")
    assert work.encoder_flops + work.prefill_flops > 0
    assert work.weight_read_bytes > 0 and work.scratch_bytes > 0
    if profile.decoder_params:
        assert work.decode_flops > 0
        assert work.decode.state_bytes > 0
        assert 0 < work.context_positions <= model.max_context_tokens
    else:
        assert work.decoder_cache_bytes == work.prefill_flops == 0
    layout = {"inkling-asr": (8, 4, 1), "inkling-small-asr": (8, 2, 1)}.get(key, _SINGLE)
    users = compute_realtime_max_users(model, layout, *_H100)
    assert users > 0
    last = compute_realtime_capacity(model, layout, users, *_H100)
    after = compute_realtime_capacity(model, layout, users + 1, *_H100)
    assert last and last.realtime_factor >= 1 and last.max_slots >= users
    assert after is None or after.realtime_factor < 1


@pytest.mark.parametrize(
    "key,params,counters",
    [
        ("mimo-v2.5-asr", 8_018_587_648, 0),
        ("nvidia-nemotron-speech-streaming-0.6b", 618_084_865, 0),
        (_NEMOTRON, 637_997_088, 0),
        ("moonshine-streaming-tiny", 44_054_721, 0),
        ("moonshine-streaming-small", 140_135_225, 0),
        ("moonshine-streaming-medium", 265_898_113, 0),
        ("nvidia-parakeet-tdt-0.6b-v3", 627_057_286, 24),
    ],
)
def test_fp32_audio_checkpoint_is_distinct_from_bf16_cast(key, params, counters):
    model = auto_configured_model(MODELS[key], "bf16")
    assert "FP32" in model.native_precision_display
    assert model.weight_bytes("bf16") == params * 4 + counters * 8
    tokenizer = 2_591_599_148 if key == "mimo-v2.5-asr" else 0
    assert model.gpu_weight_bytes("bf16") == params * 2 + counters * 8 + tokenizer
    assert model.active_weight_bytes("bf16") == params * 2
    assert model.quantization_profile("bf16").storage_format_counts["F32"] == params


def test_voxtral_incremental_encoder_and_decoder_windows_are_both_resident_and_read():
    model = MODELS["voxtral-realtime-mini-4b"]
    w = speech_chunk_work(model, "bf16")
    assert w.encoder_cache_bytes == 32 * 32 * 64 * 750 * 2 * 2 == 196_608_000
    assert w.encoder.state_bytes == 4 * w.encoder_cache_bytes
    assert w.decoder_cache_bytes == 26 * 8 * 128 * 8192 * 2 * 2
    assert w.decode.state_bytes == w.decoder_cache_bytes
    assert compute_realtime_max_users(model, _SINGLE, *_H100) == 54
    assert (
        speech_chunk_work(replace(model, cache_precision="fp8"), "bf16").encoder_cache_bytes
        == 98_304_000
    )


@pytest.mark.parametrize(
    "key,frames",
    [
        (_NEMOTRON, 7),
        ("nvidia-nemotron-speech-streaming-0.6b", 7),
        ("nvidia-parakeet-unified-0.6b", 7),
        ("nvidia-parakeet-realtime-eou-120m", 2),
        ("nvidia-multitalker-parakeet-streaming-0.6b", 14),
        ("nvidia-parakeet-tdt-0.6b-v3", 375),
    ],
)
def test_fastconformer_uses_subsampled_frames_and_transducer_buffers(key, frames):
    model = MODELS[key]
    p = model.realtime_profile
    work = speech_chunk_work(model, "bf16")
    assert work.encoder.positions == pytest.approx(frames)
    assert work.encoder.linear_flops == pytest.approx(2 * p.audio_encoder_params * frames)
    assert work.predictor_bytes > 0 and work.decode.positions > frames
    assert work.decoder_cache_bytes == 0
    if p.streaming:
        assert work.convolution_bytes == 8 * model.hidden_size * model.layers * 2
        assert work.encoder_cache_bytes > 0
    else:
        assert work.encoder_cache_bytes == work.convolution_bytes == 0


def test_nvidia_reference_is_limited_to_matching_hardware_chunk_and_precision():
    state = PlannerState(gpus=[GpuPool(1, "H100", 1)], mode="asrquality")
    add_model(state, _NEMOTRON)
    am = state.models[0]
    info = get_model_info(state, am)["realtime"]
    assert info["max_users"] == info["sample"].reference_streams == 1500
    assert info["sample"].max_slots > 1500
    assert chart_asr_quality(state)[0]["data"][0]["max_users"] == 1500
    assert native_deployment_capacity(state, am, GPUS["H100"], {}) == (1500 * 86400, 1500)
    assert "NVIDIA reference ceiling" in format_projection_report(state, None)
    assert compute_realtime_max_users(am.model, (1, 1, 2), *_H100) == 3000
    for gpu, prec in (("H200", "bf16"), ("H100", "fp8")):
        other = compute_realtime_capacity(
            am.model, _SINGLE, 1, GPUS[gpu], 0.9, 4, prec, EfficiencyParams()
        )
        assert other.reference_streams == 0
    slower = replace(
        am.model, realtime_profile=replace(am.model.realtime_profile, audio_chunk_seconds=1.12)
    )
    assert compute_realtime_capacity(slower, _SINGLE, 1, *_H100).reference_streams == 0


@pytest.mark.parametrize("size", ["tiny", "small", "medium"])
def test_moonshine_has_three_independent_caches(size):
    model = MODELS[f"moonshine-streaming-{size}"]
    p = model.realtime_profile
    assert [rate for _, rate, _ in p.audio_encoder_stages] == [200, 50]
    work = speech_chunk_work(model, "bf16")
    row = 2 * model.layers * model.kv_heads * model.head_dim * 2
    assert work.encoder_cache_bytes == 16 * row
    assert work.decoder_cache_bytes == 375 * row
    assert work.cross_cache_bytes == 1500 * row
    assert work.decode.state_bytes == (375 + 1500) * row


def test_granite_speech_splits_projector_and_enforces_combined_context_limit():
    model = MODELS["granite-4.0-1b-speech"]
    work = speech_chunk_work(model, "bf16")
    assert model.weight_bytes("bf16") == model.gpu_weight_bytes("bf16") == 4_626_414_392
    assert work.encoder.linear_flops == 2 * (440_234_332 * 1500 + 35_697_664 * 300)
    assert work.prefill.positions == 300 and work.decode.positions == 180
    assert model.max_context_tokens == 4096
    too_long = replace(
        model, realtime_profile=replace(model.realtime_profile, audio_chunk_seconds=257)
    )
    assert compute_realtime_capacity(too_long, _SINGLE, 1, *_H100) is None


def test_nemotron_speech_mamba_matrix_and_diarization_are_separate_from_kv():
    model = MODELS["nvidia-nemotron-3.5-transcribe-30b-a4b"]
    work = speech_chunk_work(model, "bf16")
    assert work.recurrent_bytes == 23 * 64 * 64 * 128 * 4 == 48_234_496
    assert work.convolution_bytes == 23 * (64 * 64 + 2 * 8 * 128) * 3 * 2
    assert (
        linear_attention_state_bytes(model, "bf16") == work.recurrent_bytes + work.convolution_bytes
    )
    assert work.encoder.attention_flops == 4 * (32 * 1280 + 31 * 512) * 375**2
    assert work.decode.state_bytes > 2 * 375 * work.recurrent_bytes
    assert compute_realtime_capacity(model, _SINGLE, 1, *_H100).max_slots == 5
    fp8 = speech_chunk_work(replace(model, cache_precision="fp8"), "fp8")
    assert fp8.recurrent_bytes == work.recurrent_bytes
    assert fp8.decoder_cache_bytes == work.decoder_cache_bytes / 2


def test_whisper_projects_cross_kv_once_but_reads_it_per_output():
    model = MODELS["whisper-large-v3"]
    work = speech_chunk_work(model, "bf16")
    assert work.cross_projection_flops == 4 * 32 * 1280**2 * 1500
    assert work.cross_cache_bytes == 2 * 32 * 1280 * 1500 * 2
    assert work.decode.state_bytes == 180 * work.cross_cache_bytes + 2 * 32 * 1280 * 2 * sum(
        range(1, 181)
    )
    half = speech_chunk_work(
        replace(model, realtime_profile=replace(model.realtime_profile, tokens_per_second=3)),
        "bf16",
    )
    assert half.cross_projection_flops == work.cross_projection_flops
    assert half.cross_attention_flops == work.cross_attention_flops / 2


@pytest.mark.parametrize("key", ["qwen3-asr-0.6b-streaming", "qwen3-asr-1.7b-streaming"])
def test_qwen_streaming_wrapper_must_finish_every_two_seconds_without_batch_reuse(key):
    model = MODELS[key]
    single = compute_realtime_capacity(model, _SINGLE, 1, *_H100)
    two = compute_realtime_capacity(model, _SINGLE, 2, *_H100)
    assert single.realtime_factor == pytest.approx(2000 / single.chunk_latency_ms)
    assert two.realtime_factor == pytest.approx(single.realtime_factor / 2)
    assert compute_realtime_max_users(model, _SINGLE, *_H100) == int(single.realtime_factor)


@pytest.mark.parametrize("key,seconds", [("inkling-asr", 1200), ("inkling-small-asr", 120)])
def test_inkling_charges_one_audio_prefill_and_distinct_routed_experts(key, seconds):
    model = MODELS[key]
    single = speech_chunk_work(model, "bf16")
    group = speech_chunk_work(model, "bf16", batch=8)
    assert single.prefill.positions == 20 * seconds
    assert single.decode.positions == 6 * seconds
    assert single.context_positions == 28 * seconds
    assert single.prefill.weight_bytes == pytest.approx(model.gpu_weight_bytes("bf16"))
    assert single.decode.weight_bytes < group.decode.weight_bytes < 8 * single.decode.weight_bytes
    assert single.decode_flops == group.decode_flops


@pytest.mark.parametrize(
    "key", ["whisper-large-v3", "qwen3-asr-1.7b", "granite-speech-5.0-470m-turboctc"]
)
def test_single_clip_traverses_all_stages_while_independent_clips_can_overlap(key):
    model = MODELS[key]
    one = compute_realtime_capacity(model, _SINGLE, 1, *_H100)
    serial = compute_realtime_capacity(model, (1, 4, 1), 1, *_H100)
    filled = compute_realtime_capacity(model, (1, 4, 1), 4, *_H100)
    assert serial.chunk_latency_ms > one.chunk_latency_ms
    assert serial.realtime_factor < one.realtime_factor
    assert serial.pipeline_interval_ms < serial.chunk_latency_ms
    assert filled.chunk_latency_ms == serial.chunk_latency_ms
    assert 4 * filled.realtime_factor > 2 * serial.realtime_factor


def test_sov_dflash_unavailable_in_settings_imports_and_report():
    state = PlannerState(gpus=[GpuPool(1, "H100", 1)], mode="asrquality")
    add_model(state, "sov-transcribe-1")
    am = state.models[0]
    set_model_spec(state, am.uid, "dflash", 15)
    assert am.spec_method == "off" and not get_model_info(state, am)["spec_options"]
    payload = serialize_scenario(state, None)
    payload["panel_a"]["models"][0].update(spec_method="dflash", spec_k=15)
    restored, _ = deserialize_scenario(payload)
    assert (restored.models[0].spec_method, restored.models[0].spec_k) == ("off", 0)
    assert "DFlash is unavailable for ASR" in format_projection_report(restored, None)


def test_audio_models_contribute_no_text_tokens_or_response_times():
    state = PlannerState(gpus=[GpuPool(1, "H100", 2)])
    add_model(state, "l8")

    def charts():
        return (
            chart_aggregate(state, [1], deployment=resolve_deployment(state)),
            chart_data_processing(state, [1]),
            chart_user_experience(state),
        )

    text = charts()
    add_model(state, "voxtral-realtime-mini-4b")
    assert charts() == text


if __name__ == "__main__":
    unittest.main()


def test_speech_replica_limits_scale_without_an_artificial_cluster_ceiling():
    m = MODELS["nvidia-parakeet-tdt-0.6b-v3"]
    args = GPUS["B300"], 0.9, 4, "bf16", EfficiencyParams()
    single = compute_realtime_max_users(m, (1, 1, 1), *args)
    cluster = compute_realtime_max_users(m, (1, 1, 8), *args)
    assert cluster == 8 * single > 262144
    extra = compute_realtime_capacity(m, (1, 1, 8), cluster + 1, *args)
    assert extra is None or extra.realtime_factor < 1
