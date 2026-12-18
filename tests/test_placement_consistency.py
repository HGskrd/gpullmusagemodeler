"""Regression cases where resident weights and serving capacity disagree."""

import pytest

from data import MODELS
from engine.economics import compute_revenue_projection
from placement import assignment_issue, plan_model_add, retune_models
from planner_service import add_model, deserialize_scenario, set_model_artifact, set_model_spec
from presentation.charts import chart_processing_pareto, chart_prompt_caching
from presentation.model_cards import get_model_info
from presentation.model_picker import picker_row
from scenarios import serialize_scenario
from state import GpuPool, ModelAssignment, PlannerState, set_model_strat
from web.api import _build_chart_payload


def short_requests(state):
    for dist in (state.in_dist, state.out_dist):
        dist[:] = [100] + [0] * (len(dist) - 1)


@pytest.mark.parametrize(
    "gpu,key,mode,precision",
    [
        ("MAC_MINI_M4_PRO", "inkling-2-mini", "userpareto", "fp8"),
        ("A100", "nanbeige43-33b", "userpareto", "fp8"),
        ("A10", "granite-switch-4.1-8b-decision", "decision", "fp8"),
        ("H100", "granite-4.0-1b-speech", "asrquality", "bf16"),
    ],
)
def test_fallback_serves_at_least_one_request(gpu, key, mode, precision):
    state = PlannerState(gpus=[GpuPool(1, gpu, 1)], mode=mode)
    row = picker_row(state, MODELS[key], None, mode == "userpareto")
    assert row.passes_fit
    add_model(state, key)
    am = state.models[0]
    assert am.prec == precision
    assert get_model_info(state, am)["runnable"]
    payload = _build_chart_payload(state, None)
    assert "notices" not in payload
    assert any(p["y"] for d in payload["datasets"] for p in d["data"])


def test_audio_state_respects_model_context():
    for model in MODELS.values():
        profile = model.realtime_profile
        if profile and not profile.audio_chunk_seconds:
            assert profile.state_tokens <= model.max_context_tokens, model.key


@pytest.mark.parametrize(
    "gpu,key,reason",
    [
        ("A100", "mistral-medium-3.5", "no KV slots"),
        ("H100", "tiny-aya-global", "context limit"),
        ("B200", "inkling-2-small", "prefill limit"),
    ],
)
def test_weights_only_cannot_pass_filter_or_auto_selection(gpu, key, reason):
    state = PlannerState(gpus=[GpuPool(1, gpu, 2 if gpu == "B200" else 1)])
    row = picker_row(state, MODELS[key], None, True)
    assert not row.passes_fit and row.fit_label == reason
    assert plan_model_add(state, MODELS[key], automatic=True) is None
    add_model(state, key)
    info = get_model_info(state, state.models[0])
    assert not info["runnable"] and info["max_slots"] == 0
    payload = _build_chart_payload(state, None)
    assert not payload["datasets"] and reason in payload["notices"][0]
    if reason == "context limit":
        short_requests(state)
        assert _build_chart_payload(state, None)["datasets"]


def test_peak_stage_headroom_and_no_partial_deployment():
    state = PlannerState(gpus=[GpuPool(1, "A100_40", 2)])
    key = "startlux-decision-v1.1-27b-instant"
    row = picker_row(state, MODELS[key], None, False)
    add_model(state, key)
    am = state.models[0]
    assert am.pp == 2
    memory = get_model_info(state, am)["prefill_mem"]
    assert f"{memory.kv_reserved / 1e9:.1f} GB" in row.fit_label
    assert "4.2 GB" in row.fit_label
    state.models.clear()
    add_model(state, "l8")
    state.gpus.append(GpuPool(3, "H100", 1))
    add_model(state, key)
    assert state.models[-1].gpu_uid == 3


def test_occupied_pool_does_not_assign_half_a_model():
    state = PlannerState(gpus=[GpuPool(1, "H100", 3)])
    add_model(state, "l8")
    add_model(state, "glm53f")
    assert state.models[-1].gpu_count == 0
    assert "not deployed" in _build_chart_payload(state, None)["notices"][0]


def test_alternate_checkpoint_same_precision_survives_export():
    state = PlannerState(gpus=[GpuPool(1, "RTX4090", 1)], profiled_non_kv_gb=1)
    short_requests(state)
    add_model(state, "qwen38-27b")
    am = state.models[0]
    assert "NVFP4-QAD" in am.artifact_id
    restored, _ = deserialize_scenario(serialize_scenario(state, None))
    assert restored.models[0].artifact_id == am.artifact_id
    assert not assignment_issue(restored, restored.models[0])


@pytest.mark.parametrize(
    "key,gpu,count,precision,backend",
    [
        ("deepseek-v4-flash", "H100", 3, "fp8", "auto"),
        ("ge4", "RTX4060TI_16", 1, "mxfp4", "expanded"),
    ],
)
def test_impossible_layout_has_no_projected_output(key, gpu, count, precision, backend):
    am = ModelAssignment(
        2,
        key,
        1,
        count,
        count,
        1,
        precision,
        execution_backend=backend,
        kv_precision="auto",
        recurrent_precision="auto",
    )
    state = PlannerState(gpus=[GpuPool(1, gpu, count)], models=[am])
    retune_models(state)
    assert not get_model_info(state, am)["runnable"]
    assert not _build_chart_payload(state, None)["datasets"]
    assert compute_revenue_projection(state, False)["models"][0]["daily_tokens_cap"] == 0


@pytest.mark.parametrize("runtime", [53.4, 54.5])
def test_drafter_cannot_displace_expanded_target_or_last_slot(runtime):
    state = PlannerState(gpus=[GpuPool(1, "H100", 1)])
    add_model(state, "l8")
    am = state.models[0]
    set_model_artifact(state, am.uid, "estimate:nvfp4", "expanded")
    state.profiled_non_kv_gb = runtime
    assert not assignment_issue(state, am)
    set_model_spec(state, am.uid, "eagle3", 4)
    assert am.spec_method == "off"
    assert not assignment_issue(state, am)


def test_legacy_phase_update_keeps_one_physical_layout():
    state = PlannerState(gpus=[GpuPool(1, "H100", 2)])
    add_model(state, "l8")
    am = state.models[0]
    am.gpu_count = 2
    set_model_strat(state, am.uid, 2, 1, 1)
    assert (am.tp, am.pp, am.dp) == (am.prefill_tp, am.prefill_pp, am.prefill_dp) == (2, 1, 1)


def test_speech_adds_no_text_processing_throughput():
    state = PlannerState(gpus=[GpuPool(1, "H100", 2)])
    add_model(state, "l8")
    before = chart_processing_pareto(state, [1, 4, 16])
    add_model(state, "granite-4.0-1b-speech")
    assert chart_processing_pareto(state, [1, 4, 16]) == before


def test_unavailable_first_copy_does_not_hide_working_cache_series():
    state = PlannerState(gpus=[GpuPool(1, "MAC_STUDIO_M5_ULTRA_256", 2)])
    for _ in range(2):
        add_model(state, "inkling-2-mini")
    assert len({d["label"] for d in chart_prompt_caching(state)["datasets"]}) == 2
    am = state.models[0]
    set_model_artifact(
        state,
        am.uid,
        next(
            o["key"]
            for o in get_model_info(state, am)["artifact_options"]
            if o["key"].startswith("hf:")
        ),
    )
    assert assignment_issue(state, am).label == "unsupported"
    assert len(chart_prompt_caching(state)["datasets"]) == 1


def test_large_pool_cannot_offset_exhausted_per_gpu_budget():
    state = PlannerState(gpus=[GpuPool(1, "A10", 100_000)], profiled_non_kv_gb=25)
    assert plan_model_add(state, MODELS["l8"]) is None


def test_auto_draft_strategy_menu_only_offers_selectable_layouts():
    s = PlannerState(
        gpus=[GpuPool(1, "RTX4090", 2)], models=[ModelAssignment(2, "l8", 1, 2, 2, 1, "bf16")]
    )
    set_model_spec(s, 2, "eagle3", 0)
    info = get_model_info(s, s.models[0])
    assert (1, 1, 2) not in info["strats"]
    assert info["strats"]


def test_prompt_cache_reports_hit_specific_memory_limit():
    from data import DIST_PRESETS

    dist = DIST_PRESETS["Long doc"]
    s = PlannerState(
        gpus=[GpuPool(1, "B300", 8)],
        models=[ModelAssignment(2, "kimi-k3", 1, 8, 8, 1, "mxfp4")],
        in_dist=dist["in"],
        out_dist=dist["out"],
    )
    dataset = chart_prompt_caching(s)["datasets"][0]
    points = dataset["data"]
    assert dataset["max_batch"] == points[0]["max_batch"] < points[-1]["max_batch"]
    assert all(0 < point["batch"] <= point["max_batch"] for point in points)
