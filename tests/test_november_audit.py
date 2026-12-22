"""Source-backed numerical and serving-contract regressions for recent catalog audits."""

from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from calc import (
    EfficiencyParams,
    _decode_attention_work,
    _linear_attention_work,
    attention_kv_read_bytes_for_sequence,
    communication_breakdown,
    compute_decision,
    compute_embedding,
    compute_memory,
    embedding_output_bytes_per_input,
    embedding_vectors_per_input,
    kv_cache_bytes_for_sequence,
    linear_attention_state_bytes,
    per_replica_recurrent_state_bytes,
    per_replica_token_kv_cache_bytes,
    per_replica_token_kv_read_bytes,
    resolve_execution,
    speech_chunk_work,
)
from data import (
    CLOUD_MODELS,
    GPUS,
    MODEL_ARTIFACT_PROFILES,
    MODELS,
    OPEN_MODEL_ARCHITECTURE_SOURCES,
    PRECISION_SPECS,
    PREVIEW_ASSUMPTIONS,
    PUBLISHED_ASR_WER,
    PUBLISHED_EMBEDDING_QUALITY,
    aa_intelligence_to_quality,
)
from data.artifacts import artifact_profiles, configured_model, default_artifact_id
from data.groups import models_by_kind
from data.hardware import GPU_TCO_PRICE_USD
from data.hardware_picker import hardware_choices
from data.specs import _storage_bytes
from data.tinybox import TINYBOX_GPU_CONFIGS
from engine.economics import _cloud_price_per_m_in_preset, current_cloud_pricing_revision


def configured(key, precision="bf16", **settings):
    return configured_model(
        key,
        default_artifact_id(MODELS[key], precision),
        settings.get("execution", "auto"),
        settings.get("kv", "bf16"),
        "auto",
        settings.get("runtime", "generic"),
        settings.get("version", ""),
    )


@pytest.mark.parametrize(
    "key,expected",
    [
        ("mimo-v2.6-flash-rl", 3_045_457_920),
        ("mimo-v2.6-pro-rl", 6_750_208_000),
    ],
)
def test_unequal_key_value_widths_charge_resident_bytes_and_value_work(key, expected):
    model = replace(MODELS[key], cache_precision="bf16")
    assert kv_cache_bytes_for_sequence(model, 131_072, "bf16") == expected
    assert (
        kv_cache_bytes_for_sequence(replace(model, cache_precision="fp8"), 131_072, "bf16")
        == expected / 2
    )
    # Each attended local row pays QK192 + V128, rather than 2*QK192.
    all_local = replace(
        model, key=key + "-local-work", attention_layers=1, local_attention_layers=1
    )
    assert (
        _decode_attention_work(all_local, 1, 128, 1)
        == 2 * model.local_attention_head_count * (192 + 128) * 128
    )


@pytest.mark.parametrize(
    "key,size,producers,local,ple,active",
    [
        ("ge2", 10_246_357_958, 15, 12, 4_697_620_480, 2_298_639_651),
        ("ge4", 15_992_314_836, 24, 20, 5_637_144_576, 4_699_496_746),
    ],
)
def test_gemma_residency_producers_and_lookup_are_independent_of_active_compute(
    key, size, producers, local, ple, active
):
    model = configured(key)
    assert model.weight_bytes("bf16") == size
    assert (model.kv_layer_count, model.local_kv_layers) == (producers, local)
    assert model.conditional_memory_weight_bytes == ple
    assert model.active_weight_bytes("bf16") == active * 2
    estimate = replace(model, selected_artifact_id="estimate:fp8")
    assert estimate.weight_bytes("fp8") == pytest.approx(
        (model.total_params - model.conditional_memory_params)
        * PRECISION_SPECS["fp8"].effective_weight_bytes_per_param
        + ple
    )
    assert estimate.active_weight_bytes("fp8") == pytest.approx(
        active * PRECISION_SPECS["fp8"].effective_weight_bytes_per_param
    )
    seq = 1024
    expected = (
        producers - local
    ) * seq * model.kv_heads * 512 * 4 + local * 512 * model.kv_heads * 256 * 4
    assert kv_cache_bytes_for_sequence(model, seq, "bf16") == expected
    assert attention_kv_read_bytes_for_sequence(model, seq, "bf16") > expected
    assert per_replica_token_kv_cache_bytes(model, seq, "bf16", 2, 1) == expected
    alias = MODELS["gemma-4-e2b-asr" if key == "ge2" else "gemma-4-e4b-asr"]
    assert alias.weight_bytes("bf16") == size


def test_gemma_e4b_does_not_fit_a_16gb_card_as_bf16():
    model = configured("ge4")
    assert (
        compute_memory(model, 1, 1, GPUS["RTX4060TI_16"], 0.9, 2, "bf16", EfficiencyParams())
        is None
    )
    assert (
        compute_memory(model, 1, 1, GPUS["RTX4090"], 0.9, 2, "bf16", EfficiencyParams()) is not None
    )
    assert MODELS["g12"].max_context_tokens == 262_144


@pytest.mark.parametrize(
    "key,size,draft",
    [
        ("q08", 1_705_977_024, 40_905_728),
        ("q2", 4_426_488_512, 121_656_320),
        ("q4", 9_078_538_752, 241_199_104),
        ("q9", 18_819_635_168, 486_581_248),
    ],
)
def test_qwen_native_subset_keeps_vision_and_optional_draft_separate(key, size, draft):
    model = configured(key)
    assert model.weight_bytes("bf16") == size
    assert model.active_weight_bytes("bf16") < size
    assert model.speculative_profiles[0].exact_weight_bytes == draft
    assert model.speculative_profiles[0].active_params <= model.speculative_profiles[0].draft_params


def test_mistral_shared_cache_consumers_and_complete_artifacts():
    model = configured("mistral-large-4", "fp8")
    assert model.weight_bytes("fp8") == 1_060_548_427_328
    assert model.weight_bytes("nvfp4") == 610_030_457_408
    assert model.spec_profile("dspark").weights_in_target
    assert kv_cache_bytes_for_sequence(model, 1000, "fp8") == 83_840_000
    assert per_replica_token_kv_cache_bytes(model, 1000, "fp8", 2, 8) == 83_840_000
    # All72 consumers gather latents, while44 indexers scan full context.
    expected = 72 * 1000 * 576 * 2 + 44 * 1000 * 256
    assert per_replica_token_kv_read_bytes(model, 1000, "fp8", 1, 8) == expected
    assert per_replica_token_kv_read_bytes(model, 1000, "fp8", 2, 8) == expected / 2


@pytest.mark.parametrize(
    "key,dim", [("pplx-embed-v2-context-0.6b", 1024), ("pplx-embed-v2-context-9b", 2048)]
)
def test_contextual_embeddings_emit_chunk_vectors_from_one_full_document(key, dim):
    model = configured(key)
    assert [embedding_vectors_per_input(model, n) for n in (512, 513, 1024)] == [1, 2, 2]
    assert embedding_output_bytes_per_input(model, 1024) == dim * 4 * 2
    # Chunk count changes output storage, not the full-document attention workload.
    result = compute_embedding(
        model, (1, 1, 1), 1, 1024, GPUS["H200"], 0.9, 4, "bf16", EfficiencyParams()
    )
    longer = compute_embedding(
        model, (1, 1, 1), 1, 2048, GPUS["H200"], 0.9, 4, "bf16", EfficiencyParams()
    )
    assert result and longer and longer.service_time > result.service_time
    assert (
        compute_embedding(
            model, (1, 1, 1), 1, 262_145, GPUS["H200"], 0.9, 4, "bf16", EfficiencyParams()
        )
        is None
    )


def test_ctc_stages_have_no_generated_tokens_or_duplicate_resident_head():
    model = configured("granite-speech-5.0-470m-turboctc")
    work = speech_chunk_work(model, "bf16")
    assert model.weight_bytes("bf16") == 946_249_856
    assert [stage[1] for stage in model.realtime_profile.audio_encoder_stages] == [50, 25, 12.5]
    assert work.prefill_flops == work.decode_flops == work.cross_attention_flops == 0
    assert kv_cache_bytes_for_sequence(model, 100_000, "bf16") == 0
    assert work.weight_read_bytes == 946_249_856
    shorter = replace(
        model, realtime_profile=replace(model.realtime_profile, audio_chunk_seconds=15)
    )
    assert speech_chunk_work(shorter, "bf16").encoder_flops == work.encoder_flops / 2


def test_new_modalities_reach_quality_or_explicit_capacity_only_surfaces():
    from placement import retune_models
    from presentation.capacity_only import capacity_without_quality
    from presentation.charts import chart_asr_quality
    from state import GpuPool, ModelAssignment, PlannerState

    context = "pplx-embed-v2-context-0.6b"
    state = PlannerState(
        gpus=[GpuPool(1, "H200", 1)], models=[ModelAssignment(2, context, 1, 1, 1, 1, "bf16")]
    )
    retune_models(state, preserve_existing=False)
    rows = capacity_without_quality(state, "embedquality")
    assert len(rows) == 1 and rows[0]["capacity"] > 0 and rows[0]["unit"] == "docs/s"
    assert "no compatible published quality" in rows[0]["note"]
    state.models = [ModelAssignment(3, "granite-speech-5.0-470m-turboctc", 1, 1, 1, 1, "bf16")]
    retune_models(state, preserve_existing=False)
    datasets = chart_asr_quality(state)
    assert len(datasets) == 1
    point = datasets[0]["data"][0]
    assert point["wer"] == 5.51 and point["max_users"] > 0
    assert "unofficial" in point["source"] and "Japanese CER" in point["source"]


def test_decider_v12_uses_one_joint_forward_and_includes_readout():
    model = configured("pplx-decider-v1.2")
    assert model.weight_bytes("bf16") == 52_173_271_520
    args = (model, (1, 1, 1), 1, 1024, GPUS["H200"], 0.9, 4, "bf16", EfficiencyParams())
    one = compute_decision(*args, questions_per_request=1)
    four = compute_decision(*args, questions_per_request=4)
    assert one and four
    assert four.rps == pytest.approx(one.rps, rel=1e-8)
    assert four.decisions_per_second == pytest.approx(one.decisions_per_second * 4, rel=1e-8)
    assert one.output_tokens == four.output_tokens == 0
    assert compute_decision(*args, options_per_question=256) is None


def cloud_quote(row, **profile):
    request = {"in_len": 1000, "out_len": 0, "tokens_per_request": 1000, **profile}
    with patch(
        "engine.economics.cloud_policy.effective_corpo_models", return_value=[("test", row)]
    ):
        return _cloud_price_per_m_in_preset(0, 0, 0, request, profile.get("hit", 0), "test")


def test_cloud_actual_output_and_input_bounds():
    row = {**CLOUD_MODELS["gpt-6-astra"], "token_efficiency": 0.125}
    assert cloud_quote(row, out_len=20_000)[0] is None
    assert cloud_quote(row, out_len=16_000)[0] is not None
    assert cloud_quote(CLOUD_MODELS["gpt-6.1-sol"], in_len=922_001)[0] is None


@pytest.mark.parametrize(
    "as_of,expected",
    [
        (None, 0.70),
        ("2026-10-19", 0.68),
        ("2026-10-20", 1.36),
        ("2026-10-28", 1.36),
        ("2026-10-29", 0.70),
    ],
)
def test_mistral_current_and_historical_prices(as_of, expected):
    info, _ = cloud_quote(CLOUD_MODELS["mistral-large-4"], pricing_as_of=as_of)
    assert info["effective_in_per_m"] == expected


def test_google_promotions_tiers_storage_and_implicit_cache_contract():
    carbon = CLOUD_MODELS["gemini-4-carbon"]
    for day, expected in (("2026-11-30", 2.0), ("2026-12-01", 4.0)):
        assert cloud_quote(carbon, pricing_as_of=day)[0]["effective_in_per_m"] == expected
    assert cloud_quote(carbon, cache_write_tokens=1)[0] is None
    assert cloud_quote(carbon, cache_storage_token_hours=1)[0] is None
    for key in ("gemini-pro", "gemini-flash-lite"):
        row = CLOUD_MODELS[key]
        standard = cloud_quote(row, in_len=0, cache_storage_token_hours=1e6)[1]
        batch = cloud_quote(
            row, in_len=0, cache_storage_token_hours=1e6, cloud_service_tier="batch"
        )[1]
        assert batch == standard
    pro = CLOUD_MODELS["gemini-pro"]
    assert (
        cloud_quote(pro, in_len=4096, hit=1)[1]
        == cloud_quote(pro, in_len=4096, hit=1, cloud_service_tier="batch")[1]
    )
    lite = CLOUD_MODELS["gemini-flash-lite"]
    assert cloud_quote(lite, in_len=4096, hit=1, cloud_service_tier="batch")[1] == pytest.approx(
        cloud_quote(lite, in_len=4096, hit=1)[1] / 2
    )


@pytest.mark.parametrize("ttl,expected", [("5m", 10.0), ("1h", 16.0)])
def test_cache_ttl_selects_published_write_rate(ttl, expected):
    info, _ = cloud_quote(
        CLOUD_MODELS["claude-fable-5.2"], in_len=4096, cache_write_tokens=1024, cache_write_ttl=ttl
    )
    assert info["effective_cache_write_per_m"] == expected
    assert (
        cloud_quote(
            CLOUD_MODELS["claude-fable-5.2"],
            in_len=4096,
            cache_write_tokens=1024,
            cache_write_ttl="12h",
        )[0]
        is None
    )
    assert (
        cloud_quote(
            CLOUD_MODELS["gpt-6.1-sol"],
            cache_write_tokens=1024,
            cache_write_ttl="12h",
            in_len=272_001,
        )[0]["effective_cache_write_per_m"]
        == 10.0
    )


def test_deepseek_calendar_is_bounded_and_weekends_stay_off_peak():
    row = CLOUD_MODELS["deepseek-v4-flash"]
    assert (
        cloud_quote(row, pricing_date_utc="2026-02-23", pricing_hour_utc=2)[0]["pricing_period"]
        == "holiday_off_peak"
    )
    assert (
        cloud_quote(row, pricing_date_utc="2026-03-02", pricing_hour_utc=2)[0]["pricing_period"]
        == "peak"
    )
    assert (
        cloud_quote(row, pricing_date_utc="2026-02-14", pricing_hour_utc=2)[0]["pricing_period"]
        == "off_peak"
    )
    assert cloud_quote(row, pricing_date_utc="2027-02-01", pricing_hour_utc=2)[0][
        "holiday_calendar_unverified"
    ]


def test_exact_formats_reconcile_and_integer_artifacts_never_claim_fp4_compute():
    for (key, _), profile in MODEL_ARTIFACT_PROFILES.items():
        if profile.captured_at == "2026-11-11":
            assert _storage_bytes(profile.storage_format_counts) == profile.total_weight_bytes, (
                key,
                profile.source_repo,
            )
    profiles = artifact_profiles("nanbeige43-33b")
    assert {p.format_scheme.encoding for p in profiles} >= {"E4M3", "INT8", "INT4"}
    integer = configured("nanbeige43-33b", "nvfp4")
    assert resolve_execution(GPUS["RTX5090"], integer, "nvfp4").path == "w4a16"
    assert (
        resolve_execution(
            GPUS["RTX5090"], replace(integer, execution_backend="native"), "nvfp4"
        ).status
        == "unsupported"
    )
    mlx = configured("lfm3-vl-2b", "nvfp4", runtime="mlx", version="0.7.11")
    assert resolve_execution(GPUS["MAC_STUDIO_M4_MAX"], mlx, "nvfp4").path == "w4a16"
    assert resolve_execution(GPUS["RTX5090"], mlx, "nvfp4").status == "unsupported"
    assert (
        resolve_execution(
            GPUS["MAC_STUDIO_M4_MAX"], replace(mlx, runtime_version="0.7.10"), "nvfp4"
        ).status
        == "unsupported"
    )


def test_all_six_r9700_systems_use_the_published_210w_limit():
    six = [config for config in TINYBOX_GPU_CONFIGS.values() if config.gpu == "6XR9700"]
    assert len(six) == 24
    assert all(config.board_watts == 210 and GPUS[config.key].tdp_watts == 210 for config in six)


@pytest.mark.parametrize("encoding,precision", [("INT4", "nvfp4"), ("INT8", "fp8")])
def test_integer_artifact_labels_do_not_inherit_float_precision_slots(encoding, precision):
    from presentation.charts import _label
    from presentation.model_cards import short_artifact_label
    from state import ModelAssignment

    profile = next(
        p for p in artifact_profiles("nanbeige43-33b") if p.format_scheme.encoding == encoding
    )
    am = ModelAssignment(
        2,
        "nanbeige43-33b",
        1,
        1,
        1,
        1,
        precision,
        artifact_id=profile.artifact_id,
        execution_backend="auto",
    )
    model = am.model
    assert model.weight_precision_display(precision) == encoding
    assert short_artifact_label(model, {"key": profile.artifact_id}) == encoding
    label = _label(am, model)
    assert encoding in label and precision.upper() not in label
    assert GPUS["CrescentIsland"].bw == 1.5e12


@pytest.mark.parametrize(
    "key",
    [
        "mistral-large-4",
        "mistral-5-flash",
        "mistral-5-nano",
        "pplx-embed-v2-context-0.6b",
        "pplx-embed-v2-context-9b",
        "pplx-decider-v1.2",
        "pplx-decider-v1.3",
        "granite-speech-5.0-470m-turboctc",
        "inkling-2-small",
        "inkling-2-mini",
        "sov-transcribe-1",
        "nvidia-nemotron-3.5-transcribe-30b-a4b",
        "ling32-flash",
        "cohere-transcribe-2.0",
        "cohere-transcribe-2.0-nano",
        "specter3-small",
        "specter3-base",
        "specter3-large",
        "specter3-late",
    ],
)
def test_new_catalog_entries_execute_and_roundtrip_a_public_planner_report(key):
    import copy

    from app_factory import create_test_app

    from web.agent_contract import EXAMPLE_REQUEST

    payload = copy.deepcopy(EXAMPLE_REQUEST)
    panel = payload["scenario"]["panel_a"]
    panel["gpus"] = [{"uid": 1, "gpu_type": "B300", "count": 8}]
    model = MODELS[key]
    panel["models"] = [
        {
            "model_key": key,
            "gpu_uid": 1,
            "gpu_count": 8,
            "prec": model.native_precision_key,
            "artifact_id": default_artifact_id(model, model.native_precision_key),
            "execution_backend": "auto",
            "kv_precision": "bf16",
            "recurrent_precision": "auto",
        }
    ]
    panel["projects"] = []
    with create_test_app(REQUEST_RATE_LIMIT=100_000).test_client() as client:
        response = client.post("/api/v1/calculate", json=payload)
        assert response.status_code == 200, response.get_json()
        result = response.get_json()
        diagnostic = result["results"]["panel_a"]["models"][0]
        assert diagnostic["runnable"], diagnostic
        assert model.name in result["report"]
        replay = client.post("/api/v1/calculate", json={**payload, "scenario": result["scenario"]})
        assert replay.status_code == 200
        assert replay.get_json()["report"] == result["report"]


@pytest.mark.parametrize(
    "key,total,active,layers,hidden,heads,sparse,gdp,gdp_heads,routed,size",
    [
        (
            "mistral-5-flash",
            422.1e9,
            24.1e9,
            92,
            5632,
            32,
            12,
            40,
            40,
            36 * 10 * 2 * 1536 * 7168,
            258_257_436_246,
        ),
        (
            "mistral-5-nano",
            95.2e9,
            6.7e9,
            72,
            3072,
            16,
            8,
            32,
            24,
            28 * 10 * 2 * 768 * 4096,
            63_283_851_710,
        ),
    ],
)
def test_mistral5_mixed_checkpoint_and_hybrid_state(
    key, total, active, layers, hidden, heads, sparse, gdp, gdp_heads, routed, size
):
    assert MODELS[key] in models_by_kind()["llm"]["Mistral"]
    model = configured(key, "mxfp4", kv="auto")
    assert (model.total_params, model.active_params, model.layers) == (total, active, layers)
    assert (model.hidden_size, model.num_heads, model.kv_heads, model.head_dim) == (
        hidden,
        heads,
        1,
        256,
    )
    assert (model.moe_routed_experts, model.moe_active_experts, model.moe_shared_experts) == (
        512,
        10,
        1,
    )
    assert model.max_context_tokens == 1_048_576
    assert {"ctx_128k", "images", "reasoning", "tools"} <= model.capabilities
    assert model.native_precision_key == "mxfp4"
    profile = MODEL_ARTIFACT_PROFILES[(key, model.selected_artifact_id)]
    source = OPEN_MODEL_ARCHITECTURE_SOURCES[key]
    assert source.config_url.endswith(f"/{profile.source_revision}/params.json")
    assert profile.captured_at == "2026-12-17"
    assert _storage_bytes(profile.storage_format_counts) == model.weight_bytes("mxfp4") == size
    # Counts from the pinned headers exclude the input table, vision, and
    # draft tensors. The untied output head stays in the unscaled text path.
    nano = key == "mistral-5-nano"
    unscaled_bytes = 5_919_416_766 if nano else 29_767_922_774
    scaled = 1_233_125_376 if nano else 0
    draft_scaled = 72_351_744 if nano else 0
    reads = unscaled_bytes + scaled * 33 / 32 + routed * 17 / 32
    shares = model.compute_shares("mxfp4")
    assert model.prefill_active_params == (5_146_509_312 if nano else 21_329_231_872)
    decode_params = model.prefill_active_params + 262_144 * hidden
    assert shares["mxfp4"] == pytest.approx(routed / decode_params)
    assert shares.get("fp8", 0) == pytest.approx(scaled / decode_params)
    assert model.compute_shares("mxfp4", "prefill")["mxfp4"] == pytest.approx(
        routed / model.prefill_active_params
    )
    assert model.conditional_memory_lookup_bytes_per_token == hidden * 2
    for phase in ("prefill", "decode"):
        assert model.active_weight_bytes("mxfp4", phase) == pytest.approx(reads)
    # A packed group replaces 64 bytes of BF16 + 4 bytes of scales with 33 bytes.
    optional = 1_799_335_936 if nano else 6_521_661_952
    assert model.gpu_weight_bytes("mxfp4") == size - (scaled + draft_scaled) / 32 * 35 - optional

    # FP8 MQA and index keys are replicated. A decode reads only the selected
    # KV positions but scans every index key, even past the 2,048-token cap.
    seq = 8192
    resident = sparse * seq * (528 + 132)
    reads = sparse * (2048 * 528 + seq * 132)
    assert per_replica_token_kv_cache_bytes(model, seq, "mxfp4", 1, 2) == resident
    assert per_replica_token_kv_read_bytes(model, seq, "mxfp4", 1, 2) == reads
    bf16 = configured(key, "mxfp4", kv="bf16")
    assert per_replica_token_kv_cache_bytes(bf16, seq, "mxfp4", 1, 2) == sparse * seq * (1024 + 132)

    # One FP32 matrix plus BF16 convolution history for Q and three K/V pairs.
    state = gdp * gdp_heads * (128 * 64 * 4 + 3 * (128 + 3 * (128 + 64)) * 2)
    assert linear_attention_state_bytes(model, "mxfp4") == state
    assert per_replica_recurrent_state_bytes(bf16, "mxfp4", 1, 2) == state / 2
    assert _linear_attention_work(model, seq) == seq * gdp * gdp_heads * 128 * 64 * 7


@pytest.mark.parametrize(
    "key,price,cached,output,score",
    [
        ("mistral-5-flash", 0.21, 0.025, 0.60, 40.4),
        ("mistral-5-nano", 0.105, 0.0125, 0.30, 35.7),
    ],
)
def test_mistral5_preview_api_rates_and_limits(key, price, cached, output, score):
    row = CLOUD_MODELS[key]
    assert row["vendor"] == "Mistral" and row["api_model"] == key
    assert row["pricing_captured_at"] == "2026-12-17"
    assert row["quality"] == MODELS[key].quality == aa_intelligence_to_quality(score)
    assert row["token_efficiency"] == MODELS[key].token_efficiency == 1.0
    quote, cost = cloud_quote(row, in_len=1000, out_len=1000, hit=0.5)
    assert quote["effective_in_per_m"] == price
    assert quote["effective_cached_in_per_m"] == cached
    assert quote["effective_out_per_m"] == output
    assert cost * quote["success_rate"] == pytest.approx((price + cached + 2 * output) / 4)
    assert cloud_quote(row, out_len=256_000)[0] is not None
    assert cloud_quote(row, out_len=256_001)[0] is None
    assert cloud_quote(row, in_len=999_999, out_len=1)[0] is not None
    assert cloud_quote(row, in_len=1_000_000, out_len=1)[0] is None


def test_december_09_ling_fp8_target_excludes_mtps_storage():
    model = configured("ling32-flash", "fp8")
    profile = MODEL_ARTIFACT_PROFILES[(model.key, model.selected_artifact_id)]
    assert model.weight_bytes("fp8") == 566_444_528_224
    assert model.weight_bytes("fp8") + 8_211_859_968 == 574_656_388_192
    assert _storage_bytes(profile.storage_format_counts) == model.weight_bytes("fp8")
    assert (model.layers, model.kv_layer_count, model.linear_attention_layers) == (72, 9, 63)
    assert model.max_context_tokens == 262_144
    from engine.inference.speculation import resolve_spec_runtime

    mtp = resolve_spec_runtime(model, "mtp", 3, 0, "fp8")
    assert mtp.additional_weight_bytes == 8_211_859_968
    assert mtp.tau == pytest.approx(2.47)
    assert mtp.profile.verify_anchor_positions + mtp.k == 4
    assert model.spec_profile("dspark") is None
    earlier = MODELS["ling31-flash-560b-a25b"]
    assert resolve_spec_runtime(earlier, "dspark", 5, 0, "fp8").tau == pytest.approx(3.298)
    assert resolve_spec_runtime(earlier, "dspark", 7, 0, "fp8").tau == pytest.approx(3.530)


@pytest.mark.parametrize(
    "key,weight_bytes,encoder_layers,english_wer",
    [
        ("cohere-transcribe-2.0", 4_294_604_558, 48, 4.39),
        ("cohere-transcribe-2.0-nano", 912_037_646, 24, 5.22),
    ],
)
def test_december_09_cohere_asr_uses_offline_encoder_and_decoder(
    key, weight_bytes, encoder_layers, english_wer
):
    model = configured(key)
    profile = model.realtime_profile
    assert profile is not None and not profile.streaming
    assert (profile.audio_chunk_seconds, profile.audio_frame_rate) == (35.0, 12.5)
    assert profile.audio_attention_layers == encoder_layers
    assert model.weight_bytes("bf16") == weight_bytes
    work = speech_chunk_work(model, "bf16")
    assert work.encoder_flops > work.decode_flops > 0
    assert work.cross_attention_flops > 0
    assert PUBLISHED_ASR_WER[key]["en_openasr7_cohere2_20261204"] == english_wer
    assert "en" not in PUBLISHED_ASR_WER[key]


def test_december_09_specter_separates_pooled_and_late_index_storage():
    base = configured("specter3-base")
    late = configured("specter3-late")
    assert late.weight_bytes("bf16") == 1_188_643_200 + 262_144
    assert embedding_vectors_per_input(base, 4096) == 1
    assert embedding_vectors_per_input(late, 4096) == 4096
    assert embedding_output_bytes_per_input(base, 4096) == 1024 * 4
    assert embedding_output_bytes_per_input(late, 4096) == 4096 * 128 * 4
    assert {base.key, late.key}.isdisjoint(PUBLISHED_EMBEDDING_QUALITY)


def test_november_22_cloud_additions_and_tier_rules():
    astra = CLOUD_MODELS["gpt-6.2-astra"]
    sol = CLOUD_MODELS["gpt-6.2-sol"]
    assert cloud_quote(astra)[0]["effective_in_per_m"] == 8.0
    assert cloud_quote(astra, in_len=272_001)[0]["effective_in_per_m"] == 16.0
    assert (
        cloud_quote(astra, in_len=4096, cache_write_tokens=1024, cache_write_ttl="12h")[0][
            "effective_cache_write_per_m"
        ]
        == 20.0
    )
    assert cloud_quote(astra, cloud_service_tier="flex")[0] is None
    assert cloud_quote(sol, cloud_service_tier="flex")[0] is None
    std_sol = cloud_quote(sol)[1]
    assert cloud_quote(sol, cloud_service_tier="background_2h")[1] == pytest.approx(std_sol * 0.7)
    assert cloud_quote(sol, cloud_service_tier="background_8h")[1] == pytest.approx(std_sol * 0.6)
    assert cloud_quote(sol, cloud_service_tier="ultrafast", pricing_as_of="2027-02-28")[
        1
    ] == pytest.approx(std_sol * 3.0)
    assert cloud_quote(sol, cloud_service_tier="ultrafast", pricing_as_of="2027-03-01T08:00:00Z")[
        1
    ] == pytest.approx(std_sol * 6.0)
    assert cloud_quote(
        CLOUD_MODELS["gpt-6.1-sol"], cloud_service_tier="ultrafast", pricing_as_of="2026-12-18"
    )[1] == pytest.approx(cloud_quote(CLOUD_MODELS["gpt-6.1-sol"])[1] * 6.0)

    neon = CLOUD_MODELS["gemini-4-neon"]
    hydrogen = CLOUD_MODELS["gemini-4-hydrogen"]
    assert cloud_quote(neon)[0]["effective_in_per_m"] == 3.0
    assert cloud_quote(hydrogen)[0]["effective_in_per_m"] == 1.5
    assert cloud_quote(neon, cache_write_tokens=1)[0] is None
    assert cloud_quote(hydrogen, cloud_service_tier="priority")[1] == pytest.approx(
        cloud_quote(hydrogen)[1] * 1.8
    )

    qwen4 = CLOUD_MODELS["qwen4-max"]
    assert cloud_quote(qwen4)[0]["effective_in_per_m"] == 1.5
    assert (
        cloud_quote(qwen4, in_len=4096, cache_write_tokens=1024, cache_write_ttl="5m")[0][
            "effective_cache_write_per_m"
        ]
        == 1.875
    )
    assert (
        cloud_quote(qwen4, in_len=4096, cache_write_tokens=1024, cache_write_ttl="1h")[0][
            "effective_cache_write_per_m"
        ]
        == 3.0
    )
    assert cloud_quote(qwen4, cloud_service_tier="batch")[1] == pytest.approx(
        cloud_quote(qwen4)[1] * 0.5
    )


def test_november_22_local_models_looped_kv_artifacts_and_drafts():
    for (key, _), profile in MODEL_ARTIFACT_PROFILES.items():
        if profile.captured_at == "2026-11-22" and profile.storage_format_counts:
            assert _storage_bytes(profile.storage_format_counts) == profile.total_weight_bytes, (
                key,
                profile.source_repo,
            )

    mini = configured("inkling-2-mini", "nvfp4")
    assert mini.weight_bytes("nvfp4") == 19_525_870_752
    assert (mini.layers, mini.kv_layer_count, mini.local_kv_layers) == (48, 48, 40)
    assert mini.parameter_passes == pytest.approx(5.4 / 3.4)
    # 40 SWA-1024 + 8 global logical visits with 8 KV heads * 128 head_dim * 2 (K+V) * 2 B (BF16).
    expected_kv = (40 * 1024 + 8 * 8192) * 8 * 128 * 2 * 2
    assert kv_cache_bytes_for_sequence(mini, 8192, "bf16") == expected_kv

    small_nvfp4 = configured("inkling-2-small", "nvfp4")
    small_fp8 = configured("inkling-2-small", "fp8")
    assert small_nvfp4.weight_bytes("nvfp4") == 390_056_448_320
    assert small_fp8.weight_bytes("fp8") == 619_379_896_320

    dec13 = configured("pplx-decider-v1.3", "bf16")
    assert dec13.weight_bytes("bf16") == 54_054_108_276
    assert (
        compute_decision(
            dec13, (1, 1, 1), 1, 1024, GPUS["H200"], 0.9, 4, "bf16", EfficiencyParams()
        )
        is not None
    )

    sov = configured("sov-transcribe-1", "bf16")
    assert sov.weight_bytes("bf16") == 53_283_115_580
    assert sov.is_asr_model and sov.realtime_profile and not sov.realtime_profile.streaming

    nt_bf16 = configured("nvidia-nemotron-3.5-transcribe-30b-a4b", "bf16")
    nt_fp8 = configured("nvidia-nemotron-3.5-transcribe-30b-a4b", "fp8")
    nt_fp4 = configured("nvidia-nemotron-3.5-transcribe-30b-a4b", "nvfp4")
    assert nt_bf16.weight_bytes("bf16") == 67_495_450_710
    assert nt_fp8.weight_bytes("fp8") == 34_666_946_014
    assert nt_fp4.weight_bytes("nvfp4") == 21_553_247_662

    assert configured("nemotron35-super-vl", "nvfp4").weight_bytes("nvfp4") == 75_010_189_968
    qwen_art_repos = {p.source_repo for p in artifact_profiles("qwen38-27b")}
    assert {"nvidia/Qwen3.8-27B-NVFP4", "nvidia/Qwen3.8-27B-NVFP4-QAD"} <= qwen_art_repos
    draft_methods = [p.method for p in MODELS["qwen38-27b"].speculative_profiles]
    assert draft_methods == [
        "dspine",
        "qwen35-4b",
        "qwen35-08b",
        "llama32-1b",
        "mtp",
        "dflash2",
        "dspark",
    ]


def test_cache_write_is_a_separate_input_bucket_and_model_studio_batch_excludes_caching():
    astra = CLOUD_MODELS["gpt-6.2-astra"]
    row, normalized = cloud_quote(astra, in_len=4096, cache_write_tokens=1024)
    assert row["billed_input_tokens"] == 3072
    assert row["billed_cached_input_tokens"] == 0
    assert row["billed_cache_write_tokens"] == 1024
    assert normalized * 4096 / 1e6 * row["success_rate"] == pytest.approx(0.034816)

    long, normalized = cloud_quote(
        astra, in_len=280_000, hit=0.25, cache_write_tokens=30_000, cache_write_ttl="12h"
    )
    assert long["effective_cache_write_per_m"] == 40
    assert normalized * 280_000 / 1e6 * long["success_rate"] == pytest.approx(
        (180_000 * 16 + 70_000 * 0.80 + 30_000 * 40) / 1e6
    )
    capped, _ = cloud_quote(astra, in_len=4096, hit=0.75, cache_write_tokens=2048)
    assert capped["billed_cache_write_tokens"] == 1024
    assert capped["billed_input_tokens"] == 0

    qwen = CLOUD_MODELS["qwen4-max"]
    batch, batch_cost = cloud_quote(qwen, hit=1, cloud_service_tier="batch")
    assert batch["billed_cached_input_tokens"] == 0
    assert batch_cost == cloud_quote(qwen, hit=0, cloud_service_tier="batch")[1]
    assert (
        cloud_quote(qwen, in_len=4096, cache_write_tokens=1024, cloud_service_tier="batch")[0]
        is None
    )


def test_current_quotes_roll_over_and_historical_prices_and_overrides_are_preserved():
    carbon = CLOUD_MODELS["gemini-4-carbon"]
    sol = CLOUD_MODELS["gpt-6.2-sol"]
    with patch("engine.market.pricing.datetime", wraps=datetime) as clock:
        clock.now.return_value = datetime(2026, 11, 30, 23, 59, tzinfo=timezone.utc)
        assert cloud_quote(carbon)[0]["effective_in_per_m"] == 2
        before = current_cloud_pricing_revision()
        clock.now.return_value = datetime(2026, 12, 1, tzinfo=timezone.utc)
        assert cloud_quote(carbon)[0]["effective_in_per_m"] == 4
        assert current_cloud_pricing_revision() != before
        assert cloud_quote(carbon, pricing_as_of="2026-11-30")[0]["effective_in_per_m"] == 2
        override = {**carbon, "price_source": "override", "price_overrides": {"in_per_m": 3}}
        assert cloud_quote(override)[0]["effective_in_per_m"] == 3
        clock.now.return_value = datetime(2027, 3, 1, 8, tzinfo=timezone.utc)
        assert cloud_quote(sol, cloud_service_tier="ultrafast")[1] == pytest.approx(
            6 * cloud_quote(sol)[1]
        )


def test_tokenhub_flash_rolls_over_at_noon_beijing():
    flash = CLOUD_MODELS["hy4-flash"]
    assert flash["api_model"] == "hy4-flash"
    assert flash["max_context_tokens"] == 1_048_576
    before, before_price = cloud_quote(flash, pricing_as_of="2026-11-30T03:59:59Z")
    after, after_price = cloud_quote(flash, pricing_as_of="2026-11-30T04:00:00Z")
    assert before["price_effective_at"] == "catalog_capture"
    assert after["price_effective_at"] == "2026-11-30T12:00:00+08:00"
    assert after_price == pytest.approx(2 * before_price)
    assert cloud_quote(flash, pricing_as_of="2026-11-15")[0] is None


@pytest.mark.parametrize(
    "key,precision,target",
    [
        ("hy4", "bf16", 1_548_929_595_126 - 6_582_933_122),
        ("hy4", "fp8", 786_294_748_086 - 3_367_867_202),
        ("hy4-flash", "bf16", 440_520_833_910 - 1_691_372_866),
        ("hy4-flash", "fp8", 287_073_129_974 - 973_185_986),
        ("ling32-air", "fp8", 129_263_339_472 - 3_087_373_440),
        ("mimo-v2.6-flash-rl", "nvfp4", 181_128_778_624 - 1_189_400_448),
    ],
)
def test_late_november_checkpoint_footprints_and_host_placement(key, precision, target):
    model = configured(key, precision)
    host = 126_723_164_960 if key == "hy4-flash" else 0
    assert model.weight_bytes(precision) == target
    assert model.system_ram_weight_bytes == host
    assert model.gpu_weight_bytes(precision) == target - host
    assert model.kv_cache_bytes_per_elem(precision) == 2


def test_hy4_flash_kv_residency_and_decode_gathers_are_distinct():
    model = configured("hy4-flash")
    seq = 4097
    main_row = 2 * (512 + 64)
    # Each completed pool holds one FP8 key and scale. The 512th selected
    # group is the current causal tail, which contains just one token here.
    index = 12 * 1024 * 132
    local = 30 * 512 * main_row
    assert kv_cache_bytes_for_sequence(model, seq, "bf16") == 12 * seq * main_row + local + index
    assert attention_kv_read_bytes_for_sequence(model, seq, "bf16") == (
        12 * (511 * 4 + 1) * main_row + local + index
    )


def test_new_gpu_profiles_preserve_sku_and_quote_boundaries():
    choices = {choice.key: choice for choice in hardware_choices()}
    rack = GPUS["HELIOS_MI450X"]
    assert rack.mem == 288e9
    assert rack.bw == 23.3e12
    assert rack.min_count == rack.count_multiple == rack.node_size == 72
    assert rack.default_tco_per_gpu_hour == 0
    assert "Quote required" in rack.price_note
    assert rack.key not in choices
    for key, memory, bandwidth, price in (
        ("RTX_SPARK_ASUS_GR1X_64", 64, 300e9, 4499.99),
        ("RTX_SPARK_MSI_EDGEMESA_128", 128, 273e9, 7499),
    ):
        gpu = GPUS[key]
        assert gpu.mem_gb == gpu.system_memory_gb == memory
        assert gpu.bw == bandwidth
        assert gpu.node_size == 1 and gpu.scale_up_p2p_bw_bidir == 0
        model = MODELS["q08"]
        efficiency = EfficiencyParams()
        comm = communication_breakdown(model, 1, 2, 16, 128, gpu, efficiency)
        assert comm.pp_cross_node_boundaries == 1
        assert comm.pp_boundary == pytest.approx(
            16 * model.hidden_size * 2 / (gpu.inter_node_bw * efficiency.link_eff) + 12e-6
        )
        assert GPU_TCO_PRICE_USD[key] == price
        assert choices[key].reviewed_at == "2026-11-25"


def test_december_06_cloud_pricing_and_lifecycle_updates():
    sol = CLOUD_MODELS["gpt-5.6-sol"]
    assert (sol["in_per_m"], sol["cached_in_per_m"], sol["out_per_m"]) == (5.00, 0.50, 30.00)
    assert (sol["cache_write_per_m"], sol["cache_write_12h_per_m"]) == (6.25, 12.50)
    assert (
        sol["long_context_in_per_m"],
        sol["long_context_cached_in_per_m"],
        sol["long_context_out_per_m"],
    ) == (10.00, 1.00, 45.00)
    assert sol["pricing_captured_at"] == "2026-12-06"
    # Historical promo remains resolvable for explicit pre-Dec-1 dates.
    promo_meta, promo_price = cloud_quote(sol, pricing_as_of="2026-11-15")
    live_meta, live_price = cloud_quote(sol, pricing_as_of="2026-12-06")
    assert promo_meta["price_effective_at"] == "2026-08-21"
    assert live_meta["price_effective_at"] == "2026-12-01"
    assert promo_meta["effective_in_per_m"] == 4.00
    assert live_meta["effective_in_per_m"] == 5.00
    assert live_price > promo_price

    argon = CLOUD_MODELS["gemini-4-argon"]
    assert "Deprecated 2026-12-01" in argon["price_note"]
    assert "2026-12-15" in argon["price_note"]
    assert "gemini-4-carbon" in argon["price_note"]

    glm54 = CLOUD_MODELS["glm-5.4"]
    assert glm54["api_model"] == "glm-5.4"
    assert (glm54["in_per_m"], glm54["cached_in_per_m"], glm54["out_per_m"]) == (1.40, 0.26, 4.40)
    assert glm54["max_context_tokens"] == 1_000_000
    assert glm54["max_output_tokens"] == 128_000

    ergo = CLOUD_MODELS["amazon-ergo"]
    assert ergo["api_model"] == "global.amazon.ergo-1.0"
    assert (ergo["in_per_m"], ergo["cached_in_per_m"], ergo["out_per_m"]) == (1.00, 0.03, 3.00)
    assert ergo["max_context_tokens"] == 1_048_576
    assert ergo["max_output_tokens"] == 131_072
    assert "images" not in ergo["capabilities"]

    qwen4_cloud = CLOUD_MODELS["qwen4-35b-a3b"]
    assert qwen4_cloud["api_model"] == "qwen4-35b-a3b"
    assert (
        qwen4_cloud["in_per_m"],
        qwen4_cloud["cached_in_per_m"],
        qwen4_cloud["out_per_m"],
    ) == (0.06, 0.06, 0.36)
    assert "cache_write_per_m" not in qwen4_cloud
    assert qwen4_cloud["cache_disabled_service_tiers"] == ("batch",)


def test_december_06_qwen4_per_artifact_host_ngram_residency():
    qwen4_bf16 = configured("qwen4-35b-a3b", "bf16")
    qwen4_fp8 = configured("qwen4-35b-a3b", "fp8")

    assert qwen4_bf16.weight_bytes("bf16") == 113_646_523_896 - 1_717_249_536
    assert qwen4_bf16.host_weight_bytes("bf16") == 40_960_917_504
    assert qwen4_bf16.gpu_weight_bytes("bf16") == (113_646_523_896 - 1_717_249_536 - 40_960_917_504)

    assert qwen4_fp8.weight_bytes("fp8") == 60_156_564_986 - 912_139_776
    assert qwen4_fp8.host_weight_bytes("fp8") == 20_480_458_752
    assert qwen4_fp8.gpu_weight_bytes("fp8") == 60_156_564_986 - 912_139_776 - 20_480_458_752
    assert qwen4_fp8.weight_memory("fp8").host_bytes == 20_480_458_752


def test_december_06_local_models_footprints_and_provenance():
    ergo = MODELS["amazon-ergo"]
    assert ergo.native_precision_key == "mxfp4"
    assert ergo.weight_bytes("mxfp4") == 625_993_710_592
    assert ergo.weight_bytes("fp8") == 1_167_159_589_888
    assert ergo.weight_bytes("bf16") == 2_215_668_481_024
    assert ergo.local_attention_layers == 48
    assert ergo.local_attention_window == 512
    assert len(ergo.speculative_profiles) == 1
    assert ergo.speculative_profiles[0].method == "dspark"
    assert ergo.speculative_profiles[0].exact_weight_bytes == 6_476_221_442

    bonsai = MODELS["ternary-bonsai-2.5-27b"]
    assert bonsai.weight_bytes("bf16") == 5_993_834_848
    assert any(
        p.total_weight_bytes == 8_595_477_990
        for (k, _), p in MODEL_ARTIFACT_PROFILES.items()
        if k == "ternary-bonsai-2.5-27b"
    )

    mcpm = MODELS["minicpm5-15b-a2.5b"]
    assert mcpm.weight_bytes("bf16") == 30_005_121_920
    assert mcpm.max_context_tokens == 524_288

    bolt2 = MODELS["nemotron35-bolt-e2b"]
    assert bolt2.weight_bytes("bf16") == 10_246_357_958
    assert bolt2.weight_bytes("mxfp4") == 4_094_252_352
    assert bolt2.gpu_weight_bytes("mxfp4") == 4_094_252_352
    assert bolt2.kv_layers == 15 and bolt2.local_kv_layers == 12

    m5u = PREVIEW_ASSUMPTIONS["gpu:MAC_STUDIO_M5_ULTRA"]
    assert m5u["captured_at"] == "2026-12-06"
    assert "$6,799" in " ".join(m5u["assumptions"])
