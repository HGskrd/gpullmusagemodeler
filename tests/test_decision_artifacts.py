"""Reproduce the 2026-12-18 decision and embedding audit thresholds offline."""

from dataclasses import replace

import pytest

from data import GPUS, MODELS, artifact_profiles
from engine.inference.decision import compute_decision
from engine.inference.execution import model_gpu_flops, resolve_execution
from engine.inference.strategies import valid_strategies
from engine.market.capacity import native_deployment_capacity
from engine.market.projection import compute_revenue_projection
from engine.placement.addition import plan_model_add
from engine.placement.eligibility import model_serves_project
from engine.placement.formats import auto_configured_model
from engine.planning import report
from presentation.chart_payload import _build_chart_payload
from presentation.model_cards import get_model_info
from presentation.model_picker import picker_row
from scenarios import deserialize_scenario, serialize_scenario
from state import GpuPool, ModelAssignment, PlannerState, _add_project_from_preset

MAPIKA = "mapika-decider-35b-a3b"
EMBED = "nvidia-nemotron-3-embed-1b"


@pytest.mark.parametrize("size", ["0.8b", "2b", "4b"])
@pytest.mark.parametrize(
    "questions,options,valid", [(16, 62, True), (17, 4, False), (1, 63, False)]
)
def test_intern_decision_engine_limits_survive_import(size, questions, options, valid):
    key = f"intern-decision-{size}"
    state = PlannerState(gpus=[GpuPool(1, "DGX_SPARK", 1)])
    plan_model_add(state, MODELS[key]).apply(state)
    project = _add_project_from_preset(state, "ticket_routing")
    project.questions_per_request = questions
    project.options_per_question = options
    state, _ = deserialize_scenario(serialize_scenario(state, None))
    am, gpu = state.models[0], state.gpus[0].gpu
    request = dict(questions_per_request=questions, options_per_question=options)
    result = compute_decision(
        am.model,
        (1, 1, 1),
        1,
        2048,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        state.prefill_efficiency,
        **request,
    )
    assert (result is not None) == valid
    assert model_serves_project(am.model, state.projects[0]) == valid
    capacity = native_deployment_capacity(state, am, gpu, {"in_len": 2048, **request})
    assert (min(capacity) > 0) if valid else capacity == (0, 0)
    projection = compute_revenue_projection(state, include_recommendations=False)
    assert (projection["projects"][0]["served"] > 0) == valid
    assert (projection["models"][0]["daily_tokens_cap"] > 0) == valid
    state.mode = "decision"
    dataset = _build_chart_payload(state, None)["datasets"][0]
    assert (dataset["case_points"][0]["y"] is not None) == valid
    assert dataset["data"][0]["y"] > 0  # one-question reference remains independent
    assert (report(state, {})["current"]["rows"][0]["served"] > 0) == valid


def test_same_length_projects_do_not_share_request_eligibility():
    state = PlannerState(gpus=[GpuPool(1, "DGX_SPARK", 1)], mode="decision")
    plan_model_add(state, MODELS["intern-decision-2b"]).apply(state)
    invalid = _add_project_from_preset(state, "ticket_routing")
    invalid.questions_per_request = 17
    state.projects.append(replace(invalid, uid=4, name="Valid", questions_per_request=16))
    for valid_first in (False, True):
        projection = compute_revenue_projection(state, include_recommendations=False)
        assert projection["models"][0]["daily_tokens_cap"] > 0
        points = _build_chart_payload(state, None)["datasets"][0]["case_points"]
        assert points[0]["x"] == points[1]["x"]
        assert [bool(p["y"]) for p in points] == [valid_first, not valid_first]
        state.projects.reverse()


@pytest.mark.parametrize(
    "key,gpu,cap,repo,resident",
    [
        (MAPIKA, "RTX5090", 0.77, "Mapika/decider-35b-a3b-nvfp4", 20_996_533_456),
        ("d3", "RTX4090", 0.80, "vllm-sr/d3-W4A16-GPTQ", 16_400_000_000),
    ],
)
def test_published_weights_change_fit_and_no_automatic_estimate_masks_it(
    key, gpu, cap, repo, resident
):
    state = PlannerState(gpus=[GpuPool(1, gpu, 1)], mu=cap)
    model = MODELS[key]
    assert not picker_row(state, model, None, False).passes_fit
    assert not plan_model_add(state, model, automatic=True)
    state.mu = 0.9
    for automatic in (True, False):
        plan = plan_model_add(state, model, automatic=automatic)
        assert plan and plan.fits_now
        assert plan.model.quantization_profile(plan.precision).source_repo == repo
        assert plan.model.gpu_weight_bytes(plan.precision) == resident
    plan.apply(state)
    restored, _ = deserialize_scenario(serialize_scenario(state, None))
    assert restored.models[0].artifact_id == plan.model.selected_artifact_id
    info = get_model_info(restored, restored.models[0])
    assert info["weight_memory"].gpu_bytes == resident
    assert info["decision"]["sample"].rps > 0


@pytest.mark.parametrize("key", [MAPIKA, "d3"])
def test_decision_nvfp4_needs_blackwell_and_a_matching_loader(key):
    model = auto_configured_model(MODELS[key], "nvfp4")
    assert model.quantization_profile("nvfp4").captured_at == "2026-12-18"
    for gpu in ("RTX4090", "H100", "MI355X"):
        for candidate in (model, MODELS[key]):
            assert not valid_strategies(candidate, 1, GPUS[gpu], 0.9, 4, "nvfp4")
    for candidate in (
        replace(model, execution_backend="w4a16"),
        replace(model, serving_runtime="mlx"),
    ):
        assert resolve_execution(GPUS["B300"], candidate, "nvfp4").status == "unsupported"
    resolved = resolve_execution(GPUS["B300"], model, "nvfp4")
    assert resolved.path == "native"
    assert model.quantization_profile("nvfp4").source_revision in resolved.recipe_source
    assert ("0.29" if key == MAPIKA else "d3q") in resolved.note
    assert 0 < model_gpu_flops(GPUS["B300"], model, "nvfp4") < GPUS["B300"].fp4


@pytest.mark.parametrize(
    "label,file_bytes,resident,path",
    [
        ("NVFP4", 17_200_947_288, 17_206_169_768, "native"),
        ("NVFP4-AWQ", 17_200_947_288, 17_206_169_768, "native"),
        ("FP8", 31_876_638_736, 31_900_000_000, "fp8"),
        ("W4A16-GPTQ", 16_060_574_928, 16_400_000_000, "w4a16"),
        ("W4A16-AWQ", 16_155_656_040, 16_500_000_000, "w4a16"),
    ],
)
def test_d3_pinned_package_includes_readout_and_respects_kernel(label, file_bytes, resident, path):
    profile = next(p for p in artifact_profiles("d3") if p.label == label)
    prec = profile.precision_key
    model = auto_configured_model(MODELS["d3"], prec, profile.artifact_id)
    assert model.weight_bytes(prec) == file_bytes + 5_222_480
    assert model.gpu_weight_bytes(prec) == resident
    assert resolve_execution(GPUS["RTX5090"], model, prec).path == path
    assert (
        resolve_execution(GPUS["RTX5090"], replace(model, serving_runtime="vllm"), prec).status
        == "unsupported"
    )
    if path == "w4a16":
        assert "INT4" in model.weight_precision_display(prec)
        for gpu in (GPUS["MI300X"], GPUS["RTX4090"]):
            assert model_gpu_flops(gpu, model, prec) == pytest.approx(gpu.bf16)
            assert (
                resolve_execution(gpu, replace(model, execution_backend="native"), prec).status
                == "unsupported"
            )
    elif path == "fp8":
        assert resolve_execution(GPUS["A100"], model, prec).status == "unsupported"
        assert resolve_execution(GPUS["MI300X"], model, prec).path == "fp8"
    else:
        assert resolve_execution(GPUS["RTX4090"], model, prec).status == "unsupported"
        assert replace(model, execution_backend="expanded").gpu_weight_bytes(prec) > 52e9


@pytest.mark.parametrize(
    "version,message",
    [
        ("0.23.1", "known issues"),
        ("v0.24.0", "known issues"),
        ("0.25.0", "tested vLLM 0.25.0"),
        ("0.22.1", "container"),
        ("0.26.0", "not validated"),
    ],
)
def test_embed_warning_is_advisory_and_specific_to_nvfp4(version, message):
    am = ModelAssignment(
        2,
        EMBED,
        1,
        1,
        1,
        1,
        "nvfp4",
        execution_backend="auto",
        serving_runtime="vllm",
        runtime_version=version,
    )
    state = PlannerState(gpus=[GpuPool(1, "DGX_SPARK", 1)], models=[am])
    info = get_model_info(state, am)
    assert info["runnable"] and info["execution"].path == "native"
    assert "14da0654050f2f01f2b8f93ac580e3972cf9d83a" in info["execution"].recipe_source
    assert message in info["execution"].note and "0.25.0" in info["execution"].note
    assert info["execution"].note in info["precision_alerts"]
    bf16 = auto_configured_model(MODELS[EMBED], "bf16")
    assert "0.25.0" not in resolve_execution(GPUS["DGX_SPARK"], bf16, "bf16").note
