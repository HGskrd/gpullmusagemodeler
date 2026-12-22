from dataclasses import replace

import pytest

from calc import resolve_spec_runtime, spec_finite_output_tau, spec_prefix_survival
from data import MODELS
from data.model_class import SpeculativeProfile


def test_survival_rejects_invalid_curves():
    for curve in ((0.8, 0.9), (float("nan"),), (-0.1,), (1.1,)):
        with pytest.raises(ValueError):
            spec_prefix_survival(0.5, len(curve), curve)


def test_finite_output_uses_prefix_distribution():
    # Two-token output: half of rounds emit two, half need another round.
    assert spec_finite_output_tau(0.9, 1, 2, (0.5,)) == pytest.approx(2 / 1.5)
    assert spec_finite_output_tau(0.9, 3, 1, (0.8, 0.6, 0.4)) == 1


def test_parallel_draft_width_is_independent_of_verification():
    profile = SpeculativeProfile(
        "DSpine test fixture",
        "dspine",
        1e8,
        5,
        True,
        2,
        0.5,
        0.1,
        "test",
        "synthetic, not a checkpoint calibration",
        proposed_tokens=3,
        prefix_survival_by_k=((3, (0.9, 0.7, 0.4)),),
        verify_anchor_positions=1,
    )
    model = replace(MODELS["q08"], speculative_profiles=(profile,))
    result = resolve_spec_runtime(model, "dspine", 2, 0, "bf16")
    assert result is not None
    assert result.proposed_tokens == 3
    assert result.k == 2
    assert result.tau == pytest.approx(2.6)
    override = resolve_spec_runtime(model, "dspine", 2, 0.5, "bf16")
    assert override is not None
    assert override.tau == pytest.approx(1.75)
    with pytest.raises(ValueError):
        resolve_spec_runtime(model, "dspine", 4, 0, "bf16")


def test_dspine_checkpoint_cache_and_acceptance():
    from calc import draft_cache_bytes

    model = MODELS["qwen38-27b"]
    runtime = resolve_spec_runtime(model, "dspine", 15, 0, "bf16")
    assert runtime is not None
    assert runtime.tau == pytest.approx(4.48)
    assert runtime.draft_weight_bytes == 4_051_824_128
    assert draft_cache_bytes(runtime, 8192, 1, 1, 0) == 167_772_160
    assert draft_cache_bytes(runtime, 100000, 1, 1, 0) == 167_772_160
    assert draft_cache_bytes(runtime, 8192, 1, 16, 0) == 167_772_160 / 8


@pytest.mark.parametrize(
    "key,reads",
    [("mistral-5-nano", 1_732_102_144), ("mistral-5-flash", 3_601_978_880)],
)
def test_mistral5_mtp_shares_weights_but_reads_active_experts_and_logits(key, reads):
    from calc import draft_cache_bytes
    from engine.inference.memory import resident_weights_per_gpu

    model = MODELS[key]
    spec = resolve_spec_runtime(model, "mtp", 0, 0, "mxfp4")
    assert spec is not None
    assert spec.profile.supported_ks == (3,)
    assert (spec.k, spec.passes, spec.profile.verify_anchor_positions) == (3, 3, 1)
    assert spec.tau == pytest.approx(2.3, abs=0.01)
    assert spec.draft_weight_bytes == reads
    assert spec.additional_weight_bytes == (
        1_799_335_936 if key.endswith("nano") else 6_521_661_952
    )
    assert (
        resident_weights_per_gpu(model, 1, 1, "mxfp4", spec)
        == model.gpu_weight_bytes("mxfp4") + spec.additional_weight_bytes
    )
    assert (
        resident_weights_per_gpu(model, 2, 1, "mxfp4", spec)
        > resident_weights_per_gpu(model, 1, 1, "mxfp4", spec) / 2
    )
    expanded = resolve_spec_runtime(
        replace(model, execution_backend="expanded"), "mtp", 3, 0, "mxfp4"
    )
    assert expanded.additional_weight_bytes == spec.profile.draft_params * 2
    assert expanded.draft_weight_bytes == (
        model.hybrid_moe.draft.bytes(1, 2, 10 / 512) + (262_144 + 1) * model.hidden_size * 2
    )
    # The draft inherits target KV precision. Its index keeps one FP32
    # scale per 128 FP8 entries. Only reads of the main KV are capped.
    for kv, row in (("fp8", 528), ("bf16", 1024)):
        runtime = resolve_spec_runtime(replace(model, cache_precision=kv), "mtp", 3, 0, "mxfp4")
        for length in (128, 8192):
            assert draft_cache_bytes(runtime, length, 1, 2, 0) == length * (row + 132)
            assert draft_cache_bytes(runtime, length, 1, 2, 0, read=True) == (
                min(2048, length) * row + length * 132
            )


def test_mistral5_nano_spark_auto_and_manual_mtp():
    from domain.hardware import add_gpu
    from engine.placement.resolution import resolve_deployment
    from planner_service import add_model, set_model_spec
    from presentation.chart_payload import _build_chart_payload
    from presentation.model_cards import get_model_info
    from presentation.reports import format_projection_report
    from presentation.series.generation import chart_user_pareto
    from state import PlannerState

    state = PlannerState()
    add_gpu(state, "DGX_SPARK", 1)
    add_model(state, "mistral-5-nano")
    am = state.models[0]

    def point():
        return chart_user_pareto(state, [1], deployment=resolve_deployment(state))[0]["data"][0]

    baseline = point()
    assert baseline["spec_method"] == "off"
    assert baseline["lat"] == pytest.approx(53.65, abs=0.01)
    before = get_model_info(state, am)
    assert before["decode_mem"].weights == 60_056_650_174
    assert before["decode_max_slots"] == 636
    for k in (0, 3):
        set_model_spec(state, am.uid, "mtp", k)
        draft = point()
        assert (draft["spec_method"], draft["spec_k"], draft["spec_auto"]) == ("mtp", 3, k == 0)
        assert draft["lat"] == pytest.approx(46.56, abs=0.01)
        info = get_model_info(state, am)
        assert info["spec"]["unmeasured_prior"]
        assert info["decode_mem"].weights == info["weight_memory"].gpu_bytes == 61_855_986_110
        assert info["decode_max_slots"] == 263
        assert (
            "1.73 GB read for one draft token, 1.80 GB optional MTP weights (allocated)"
            in format_projection_report(state, None)
        )

    # Even when the summary picks MTP, the Auto plot can reclaim the
    # target-only cache beyond the last point available to a fixed depth.
    manual = _build_chart_payload(state, None)["datasets"][0]
    assert manual["data"][-1]["users"] == 263
    set_model_spec(state, am.uid, "mtp", 0)
    auto = _build_chart_payload(state, None)["datasets"][0]
    assert auto["data"][-1]["users"] == 636
    assert auto["data"][-1]["spec_k"] == 0
    assert get_model_info(state, am)["decode_max_slots"] == 263
    set_model_spec(state, am.uid, "mtp", 3)

    # A workload with low acceptance can lose the entire speedup.
    state.spec_acceptance = 0.1
    assert point()["lat"] > baseline["lat"]
    set_model_spec(state, am.uid, "mtp", 0)
    assert point()["lat"] == baseline["lat"]
    assert get_model_info(state, am)["decode_mem"] == before["decode_mem"]
    set_model_spec(state, am.uid, "off", 0)
    assert point() == baseline


def test_auto_off_card_memory_and_scorecard_match_baseline():
    from calc import spec_optimization_for
    from presentation.model_cards import get_model_info, tech_scorecard
    from state import GpuPool, ModelAssignment, PlannerState

    state = PlannerState(
        gpus=[GpuPool(1, "H100", 1)],
        models=[
            ModelAssignment(2, "qwen38-27b", 1, 1, 1, 1, "bf16", spec_method="dspine", spec_k=0)
        ],
    )
    am = state.models[0]
    selection = spec_optimization_for(state, am, am.model)
    assert not selection.beneficial
    auto = get_model_info(state, am)
    auto_score = tech_scorecard(state, {"p": {"models": []}})
    assert auto["spec"]["active"] is False
    assert auto["spec"]["candidate_feasible"] is False
    assert auto["spec"]["speedup"] == 0
    assert auto["spec"]["probe_bs"] == selection.probe_concurrency
    am.spec_method = "off"
    baseline = get_model_info(state, am)
    baseline_score = tech_scorecard(state, {"p": {"models": []}})
    assert auto["decode_max_slots"] == baseline["decode_max_slots"]
    assert auto["decode_mem"] == baseline["decode_mem"]
    assert {k: v for k, v in auto_score[0].items() if k != "info"} == {
        k: v for k, v in baseline_score[0].items() if k != "info"
    }


def test_dspine_manual_card_and_scenario_round_trip():
    from presentation.model_cards import get_model_info
    from scenarios import deserialize_scenario, serialize_scenario
    from state import GpuPool, ModelAssignment, PlannerState

    state = PlannerState(
        gpus=[GpuPool(1, "H100", 1)],
        models=[
            ModelAssignment(2, "qwen38-27b", 1, 1, 1, 1, "bf16", spec_method="dspine", spec_k=15)
        ],
    )
    restored, _ = deserialize_scenario(serialize_scenario(state, None))
    am = restored.models[0]
    assert (am.spec_method, am.spec_k) == ("dspine", 15)
    manual = get_model_info(restored, am)
    spec = manual["spec"]
    assert spec["active"]
    assert spec["unmeasured_prior"]
    assert (spec["proposed_tokens"], spec["draft_passes"], spec["verify_positions"]) == (15, 1, 16)
    assert spec["accepted_tokens"] == pytest.approx(3.48)
    am.spec_method = "off"
    baseline = get_model_info(restored, am)
    assert manual["decode_mem"].weights - baseline["decode_mem"].weights == pytest.approx(
        4_051_824_128
    )


def test_memory_bar_includes_active_draft_weights():
    from app_factory import create_test_app
    from flask import render_template

    from calc import strategy_label
    from data import GPUS
    from presentation.model_cards import get_model_info
    from state import GpuPool, ModelAssignment, PlannerState

    state = PlannerState(
        gpus=[GpuPool(1, "H100", 1)],
        models=[
            ModelAssignment(2, "qwen38-27b", 1, 1, 1, 1, "bf16", spec_method="dspine", spec_k=15)
        ],
    )
    with create_test_app().test_request_context():

        def render():
            return render_template(
                "partials/membar.html",
                state=state,
                MODELS=MODELS,
                GPUS=GPUS,
                strategy_label=strategy_label,
                get_model_info=get_model_info,
            )

        assert "weights 59.6 GB" in render()
        state.models[0].spec_k = 0
        assert "weights 55.6 GB" in render()
