"""Numerical invariants from the 2026-12-18 text checkpoint audit."""

import pytest

from data import (
    MODELS,
    OPEN_MODEL_ARCHITECTURE_SOURCES,
    artifact_options,
    artifact_profiles,
    configured_model,
    default_artifact_id,
)
from data.groups import _model_kind
from data.specs import _storage_bytes
from scenarios import deserialize_planner_state


def native(key, backend="auto"):
    base = MODELS[key]
    return configured_model(
        key, default_artifact_id(base, base.native_precision_key), backend, "auto", "auto"
    )


def test_text_payloads_reconcile_with_all_nonempty_dtype_inventories():
    for key, model in MODELS.items():
        if _model_kind(model) != "llm":
            continue
        if key == "mm31":
            assert "proxy" in model.native_precision_display
            continue
        assert model.quantization_profile(model.native_precision_key), key
        for profile in artifact_profiles(key):
            if profile.storage_format_counts:
                assert (
                    _storage_bytes(profile.storage_format_counts) == profile.total_weight_bytes
                ), (key, profile.artifact_id)


@pytest.mark.parametrize(
    "key,params,payload,read",
    [
        ("n3", 3_849_090_048, 4_671_990_488, 3_831_823_064),
        ("n8", 8_918_026_240, 10_420_523_960, 8_489_845_688),
        ("n14", 13_945_031_680, 15_726_582_880, 13_506_499_680),
        ("dv24", 24_011_361_280, 25_792_912_480, 23_572_829_280),
        ("dv123", 125_025_988_608, 128_249_391_520, 125_028_190_624),
        ("mistral-medium-3.5", 127_704_210_176, 133_605_834_656, 125_028_190_624),
        ("ms4", 119_401_298_944, 120_922_770_560, 6_651_818_240),
    ],
)
def test_static_fp8_preserves_retained_tensors_and_expands_only_at_load(key, params, payload, read):
    model = native(key)
    assert model.native_precision_key == "fp8"
    profile = model.quantization_profile("fp8")
    assert profile.source_revision == OPEN_MODEL_ARCHITECTURE_SOURCES[key].revision
    assert profile.format_scheme.block_shape == ()
    assert model.total_params == params
    assert model.weight_bytes("fp8") == model.gpu_weight_bytes("fp8") == payload
    assert model.active_weight_bytes("fp8") == pytest.approx(read, abs=1)
    expanded = native(key, "expanded")
    assert expanded.weight_bytes("fp8") == payload
    assert expanded.gpu_weight_bytes("fp8") == params * 2
    assert expanded.active_weight_bytes("fp8") == 2 * (
        model.active_weight_params or model.active_params
    )


@pytest.mark.parametrize(
    "key,payload,excluded",
    [
        ("q35", 71_903_655_008, 1_689_281_536),
        ("glm45a", 220_937_661_440, 7_233_147_392),
        ("glm45", 716_675_611_392, 11_079_924_864),
        ("glm46", 713_571_826_432, 7_976_139_904),
        ("glm47", 716_675_611_392, 11_079_924_864),
        ("glm47f", 62_442_983_168, 2_556_189_440),
        ("glm53", 755_617_140_416, 10_032_632_960),
        ("nem3s", 247_222_108_160, 5_884_651_520),
        ("nemotron35-lightning", 65_826_538_624, 2_670_652_160),
        ("mimo-v2.5", 315_031_102_208, 1_189_400_448),
        ("mimo-v2.5-pro", 1_033_369_538_304, 2_463_635_712),
    ],
)
def test_target_only_load_keeps_complete_checkpoint_bytes(key, payload, excluded):
    m = native(key)
    p = m.native_precision_key
    assert m.weight_bytes(p) == payload
    assert m.gpu_weight_bytes(p) == payload - excluded
    assert m.active_weight_bytes(p) < m.gpu_weight_bytes(p)
    estimate = configured_model(key, f"estimate:{p}", "auto", "auto", "auto")
    assert estimate.gpu_weight_bytes(p) == estimate.weight_bytes(p)


@pytest.mark.parametrize(
    "key,untied_rows,inactive",
    [
        ("qwen38-27b", 248_320, 460_730_096 + 424_699_392),
        ("muse-glimmer-30b", 202_048, 1_921_845_760),
        ("mimo-v2.6-distill-qwen-9b", 248_320, 456_010_480),
        ("granite42-3b", 100_352, 0),
        ("granite42-8b", 100_352, 0),
        ("granite42-30b", 100_352, 0),
        ("lfm2.5-vl-3b", 0, 426_285_296),
        ("g31", 0, 575_743_536),
    ],
)
def test_text_path_keeps_output_projection_and_one_untied_input_row(key, untied_rows, inactive):
    m = native(key)
    active = m.total_params - inactive - untied_rows * m.hidden_size
    assert m.active_params == active
    for phase in ("prefill", "decode"):
        assert m.active_weight_bytes("bf16", phase) == 2 * (
            active + (m.hidden_size if untied_rows else 0)
        )


@pytest.mark.parametrize(
    "key,read",
    [
        ("ling31-flash-560b-a25b", 25_070_223_488),
        ("ling32-flash", 25_070_223_488),
        ("kolibri-1-78b-a3.46b", 3_835_706_240),
        ("nemotron35-bolt-74b", 24_079_678_824 * 9 / 74),
    ],
)
def test_bf16_compute_proxy_does_not_expand_reads(key, read):
    m = native(key)
    p = m.native_precision_key
    assert m.compute_shares(p) == {"bf16": 1.0}
    assert m.active_weight_bytes(p) == pytest.approx(read, abs=1)
    assert native(key, "expanded").active_weight_bytes(p) == m.active_params * 2


@pytest.mark.parametrize(
    "key,active,read",
    [
        ("hy4-preview", 48_315_154_333, 58_364_460_148),
        ("glm53", 40_298_947_584, 41_383_447_104),
        ("mimo-v2.5", 14_820_985_024, 17_207_905_152),
        ("mimo-v2.5-pro", 40_957_492_608, 49_438_754_304),
        ("ml3", 39_007_443_968, 40_929_199_616),
    ],
)
def test_fp8_one_position_reads_include_only_executed_experts_and_scales(key, active, read):
    m = native(key)
    assert m.active_params == active
    assert m.active_weight_bytes("fp8") == pytest.approx(read, abs=1)
    assert native(key, "expanded").active_weight_bytes("fp8") == active * 2


def test_fp32_storage_and_serving_cast_are_independent():
    m = native("cr13")
    assert m.quantization_profile("bf16").format_scheme.encoding == "FP32 storage"
    assert m.weight_bytes("bf16") == 5_381_726_208
    assert m.gpu_weight_bytes("bf16") == 2_690_863_104
    assert m.active_weight_bytes("bf16") == (1_345_431_552 - 32_001 * 2048) * 2


@pytest.mark.parametrize(
    "key,archive",
    [
        ("rwkv7-g1d-01b", 382_223_725),
        ("rwkv7-g1d-04b", 901_776_749),
        ("rwkv7-g1f-15b", 3_055_445_693),
        ("rwkv7-g1f-29b", 5_896_275_005),
        ("rwkv7-g1g-72b", 14_400_007_869),
        ("rwkv7-g1g-133b", 26_540_868_485),
    ],
)
def test_historical_rwkv_archive_overhead_is_not_resident(key, archive):
    m = native(key)
    profile = m.quantization_profile("bf16")
    assert profile.container == "pytorch"
    assert profile.source_url.endswith(".pth") and profile.source_revision in profile.source_url
    assert m.weight_bytes("bf16") == archive
    assert m.gpu_weight_bytes("bf16") == 2 * m.total_params < archive
    assert m.active_weight_bytes("bf16") == 2 * (m.total_params - 65_535 * m.hidden_size)


def test_flash_0731_target_stops_before_three_dspark_layers():
    model = MODELS["deepseek-v4-flash"]
    ratios = model.attention_compression_ratios
    assert len(ratios) == model.layers == 43
    assert ratios[:2] == (0, 0)
    assert ratios[2::2] == (4,) * 21
    assert ratios[3::2] == (128,) * 20
    assert model.sparse_indexer_layers == 21


@pytest.mark.parametrize(
    "key,native_bytes,converted",
    [
        ("deepseek-v4-flash", 166_878_536_440, 175_535_844_088),
        ("deepseek-v4-pro", 892_727_580_904, 941_084_273_896),
    ],
)
def test_deepseek_release_and_converted_shards(key, native_bytes, converted):
    model = MODELS[key]
    src = OPEN_MODEL_ARCHITECTURE_SOURCES[key]
    profile = model.quantization_profile("mxfp4")
    assert src.repository.endswith(profile.source_repo)
    assert src.config_url.endswith(f"{profile.source_revision}/inference/config.json")
    assert model.weight_bytes("mxfp4") == native_bytes
    assert model.weight_bytes("nvfp4") == model.gpu_weight_bytes("nvfp4") == converted
    assert "lower bound" not in model.quantization_profile("nvfp4").storage_evidence


def test_scale_counts_are_physical_elements():
    qwen = MODELS["qwen38-2.4t-a95b"].quantization_profile("nvfp4")
    assert qwen.storage_format_counts["F8_E4M3"] == 39_889_928_192 + 148_176_371_712
    assert qwen.storage_format_counts["F32"] == 283_498
    assert qwen.total_weight_bytes == 1_444_420_107_432
    assert native("hy4-preview").weight_bytes("fp8") == 813_765_813_492
    assert native("qwen38-flash-next").weight_bytes("bf16") == 359_999_963_128
    assert MODELS["qwen38-flash-next"].weight_bytes("fp8") == 185_502_232_570
    assert native("ml3").weight_bytes("fp8") == 681_499_857_920


def restored(key, artifact_id):
    return deserialize_planner_state(
        {
            "gpus": [{"uid": 1, "gpu_type": "B300", "count": 1}],
            "models": [
                {
                    "gpu_uid": 1,
                    "model_key": key,
                    "gpu_count": 1,
                    "prec": "bf16",
                    "artifact_id": artifact_id,
                }
            ],
        }
    ).models[0]


@pytest.mark.parametrize("key", ["n3", "n8", "n14", "dv24", "dv123", "mimo-v2.5", "mimo-v2.5-pro"])
def test_old_bf16_slots_restore_as_conversions_with_same_precision(key):
    am = restored(key, "native:bf16")
    assert am.prec == "bf16"
    assert am.artifact_id == "estimate:bf16"
    assert am.model.weight_bytes(am.prec) == 2 * am.model.total_params
    assert am.model.native_precision_key == "fp8"
    assert am.model.kv_cache_bytes_per_elem("fp8") == 2


def test_historical_bolt_pin_is_only_available_to_existing_assignments():
    m = native("nemotron35-bolt-e4b")
    old = "hf:nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16@49843eed8db1f1c616c47af75cfd36e07aec0667"
    assert m.selected_artifact_id.endswith("45cdd367821cb229f1484dfa665954f738f710dc")
    assert m.quantization_profile("bf16").captured_at == "2026-12-18"
    assert old not in {o["key"] for o in artifact_options(m)}
    am = restored(m.key, old)
    assert am.artifact_id == old
    assert am.model.quantization_profile("bf16").source_kind == "historical"
    assert old in {o["key"] for o in artifact_options(am.model)}


def test_unpinned_native_slot_with_unchanged_format_picks_up_release_pin():
    am = restored("l8", "native:bf16")
    assert am.artifact_id == default_artifact_id(MODELS["l8"], "bf16")
    assert am.artifact_id.startswith("hf:")


def test_saved_native_slots_still_have_picker_entries():
    from data.artifacts import saved_artifact_id
    from data.models import LEGACY_TEXT_NATIVE_PRECISIONS

    for m in MODELS.values():
        previous = LEGACY_TEXT_NATIVE_PRECISIONS.get(m.key, m.native_precision_key)
        key = saved_artifact_id(m, previous, f"native:{previous}")
        assert key == default_artifact_id(m, previous)
        assert key in {o["key"] for o in artifact_options(m)}, m.key


@pytest.mark.parametrize(
    "key", ["q35", "glm45a", "glm45", "glm46", "glm47", "glm47f", "mimo-v2.5", "mimo-v2.5-pro"]
)
def test_mtp_restores_the_optional_inventory_exactly_once(key):
    from engine.inference.speculation import resolve_spec_runtime

    m = native(key)
    prec = m.native_precision_key
    spec = resolve_spec_runtime(m, "mtp", 0, 0, prec)
    assert 0 < spec.draft_weight_bytes <= spec.additional_weight_bytes
    assert m.gpu_weight_bytes(prec) + spec.additional_weight_bytes == m.weight_bytes(prec)


@pytest.mark.parametrize("prec", ["mxfp4", "nvfp4"])
def test_saturating_deepseek_target_reads_exclude_bundled_draft_and_input_rows(prec):
    from engine.inference.overheads import _active_weight_bytes

    m = MODELS["deepseek-v4-flash"]
    all_target = m.weight_bytes(prec) - 10_862_838_300 - 2 * 129279 * 4096
    assert _active_weight_bytes(m, prec, positions=65536) == pytest.approx(all_target)
    assert _active_weight_bytes(m, prec) < all_target


def test_qwen_ple_and_bundled_modules_do_not_become_experts():
    from engine.inference.overheads import _active_weight_bytes

    m = native("qwen38-flash-next")
    assert _active_weight_bytes(m, "bf16", positions=65536) == pytest.approx(
        12e9 + 48 * 3 * 2560 * 640 * 502 * 2
    )


def test_hybrid_estimated_conversions_use_the_same_layer_inventory_as_residency():
    for key in ["mistral-5-flash", "mistral-5-nano"]:
        for option in artifact_options(MODELS[key]):
            if option["key"].startswith("estimate:"):
                p = option["precision"]
                m = configured_model(key, option["key"], "auto", "auto", "auto")
                assert m.weight_bytes(p) == m.gpu_weight_bytes(p)


def test_all_published_local_models_resolve_to_a_revision_and_separate_package_overhead():
    for key, m in MODELS.items():
        profile = m.quantization_profile(m.native_precision_key)
        if m.local_capacity_proxy:
            assert profile is None
            continue
        assert profile and len(profile.source_revision) == 40, key
        if profile.container == "nemo" or key in {"fun-asr-nano-2512", "bge-m3"}:
            assert m.weight_bytes("bf16") > m.gpu_weight_bytes("bf16") == 2 * m.total_params
            assert "package" in profile.storage_evidence
            assert m.active_weight_bytes("bf16") == 2 * m.active_params
