"""Regression cases for release-specific serving choices reviewed 2026-12-18."""

from dataclasses import replace

import pytest

from calc import EfficiencyParams, compute_memory, resolve_execution
from data import GPUS, MODELS, artifact_options, artifact_profiles, configured_model
from engine.inference.attention import context_supported
from engine.placement.addition import plan_model_add
from engine.placement.eligibility import model_serves_project
from engine.placement.resolution import assignment_issue
from planner_service import deserialize_scenario
from presentation.charts import _label
from presentation.compare import _models
from presentation.model_cards import short_artifact_label
from presentation.reports import format_projection_report
from scenarios import serialize_scenario
from state import GpuPool, ModelAssignment, PlannerState, Project, set_model_artifact

BONSAI = "ternary-bonsai-2-27b"
SUCCESSOR = "ternary-bonsai-2.5-27b"
MAC = GPUS["MAC_MINI_M4_PRO_48"]


def image_project():
    return Project(9, "Invoices", 0.1, 1e6, 10, requires=frozenset({"images"}), min_success_rate=0)


def test_chat_on_3060_reclaims_only_the_optional_projector():
    state = PlannerState(gpus=[GpuPool(1, "RTX3060_12", 1)])
    plan = plan_model_add(state, MODELS[BONSAI])
    assert plan and plan.fits_now and plan.model.text_only_artifact
    plan.apply(state)
    am = state.models[0]
    assert not model_serves_project(am.model, image_project())
    assert "PTQ1_0 text" in _label(am, am.model)
    assert "PTQ1_0 text" in _models(state)[0]
    assert "GPU 5.947 GB" in format_projection_report(state, None)
    gpu = state.gpus[0].gpu
    text_mem = compute_memory(am.model, 1, 1, gpu, 0.9, 4, am.prec, state.decode_efficiency)
    assert text_mem.kv_budget == pytest.approx(836_284_050.56)
    vision = next(p for p in artifact_profiles(BONSAI) if not p.text_only)
    set_model_artifact(state, am.uid, vision.artifact_id)
    vision_mem = compute_memory(am.model, 1, 1, gpu, 0.9, 4, am.prec, state.decode_efficiency)
    assert vision_mem.weights - text_mem.weights == 629_246_976
    assert vision_mem.kv_reserved == text_mem.kv_reserved - 629_246_976
    assert assignment_issue(state, am).label == "no KV slots"
    assert model_serves_project(am.model, image_project())
    state = PlannerState(gpus=[GpuPool(1, "RTX3060_12", 1)], projects=[image_project()])
    assert not plan_model_add(state, MODELS[BONSAI]).fits_now
    assert plan_model_add(state, MODELS[BONSAI], automatic=True) is None


@pytest.mark.parametrize("key", [k for k in MODELS if k.startswith("ternary-bonsai")])
def test_image_demand_selects_projector_and_text_pack_cannot_serve_it(key):
    state = PlannerState(gpus=[GpuPool(1, "H100", 1)], projects=[image_project()])
    plan = plan_model_add(state, MODELS[key])
    assert plan and plan.fits_now and "images" in plan.model.capabilities
    assert "Q8 vision" in plan.model.weight_precision_display(plan.precision)
    plan.apply(state)
    restored, _ = deserialize_scenario(serialize_scenario(state, None))
    am = restored.models[0]
    assert am.artifact_id == plan.model.selected_artifact_id
    assert am.model.weight_bytes(am.prec) == plan.model.weight_bytes(plan.precision)
    text = next(p for p in artifact_profiles(key) if p.text_only)
    set_model_artifact(restored, am.uid, text.artifact_id)
    assert assignment_issue(restored, am).label == "needs vision"
    assert not model_serves_project(am.model, restored.projects[0])
    legacy = ModelAssignment(2, key, 1, 1, 1, 1, "bf16", artifact_id=text.artifact_id)
    assert "images" not in legacy.model.capabilities


def test_prismml_gguf_requires_a_supported_fork_backend():
    text = next(p for p in artifact_profiles(BONSAI) if p.text_only)
    model = configured_model(BONSAI, text.artifact_id, "auto", "auto", "auto")
    for gpu in (GPUS["H100"], MAC):
        result = resolve_execution(gpu, model, "bf16")
        assert result.path == "PTQ1_0" and "PrismML" in result.note
    assert resolve_execution(GPUS["MI300X"], model, "bf16").status == "unsupported"
    for other in (
        replace(model, serving_runtime="vllm"),
        replace(model, execution_backend="w4a16"),
    ):
        assert resolve_execution(GPUS["H100"], other, "bf16").status == "unsupported"


def test_bundled_mlx_loader_is_specific_to_2bit_and_preserves_vision():
    pack = next(
        p for p in artifact_profiles(SUCCESSOR) if p.format_scheme.encoding.startswith("MLX")
    )
    model = configured_model(SUCCESSOR, pack.artifact_id, "auto", "auto", "auto", "mlx", "0.6.3")
    result = resolve_execution(MAC, model, "bf16")
    assert result.path == "MLX 2-bit" and result.status == "estimated"
    assert "signed Hadamard" in result.note and "INT4" not in result.note
    assert pack.source_revision in result.recipe_source
    assert "images" in model.capabilities
    assert short_artifact_label(model, {"key": pack.artifact_id}) == "MLX 2-bit"
    assert (
        compute_memory(model, 1, 1, MAC, 0.9, 4, "bf16", EfficiencyParams()).weights
        == 8_595_477_990
    )
    for other in (
        replace(model, runtime_version="0.6.2"),
        replace(model, runtime_version="0.7.11"),
        replace(model, runtime_version="latest"),
        replace(model, serving_runtime="vllm"),
        replace(model, execution_backend="native"),
        replace(model, execution_backend="w4a16"),
    ):
        assert compute_memory(other, 1, 1, MAC, 0.9, 4, "bf16", EfficiencyParams()) is None
    assert resolve_execution(GPUS["H100"], model, "bf16").status == "unsupported"
    lfm = replace(
        MODELS["lfm3-vl-2b"],
        execution_backend="auto",
        serving_runtime="mlx",
        runtime_version="0.6.3",
    )
    assert resolve_execution(MAC, lfm, "nvfp4").status == "unsupported"
    assert resolve_execution(MAC, replace(lfm, runtime_version="0.7.11"), "nvfp4").path == "w4a16"


def test_lfm_26b_context_includes_output_and_preserves_the_native_checkpoint():
    model = MODELS["lfm2.5-2.6b"]
    assert model.weight_bytes("bf16") == 5_394_397_184
    assert context_supported(model, 129_000, 1)
    assert context_supported(model, 131_071, 1)
    assert not context_supported(model, 131_072, 1)
    assert not context_supported(MODELS["lfm2.5-8b-a1b"], 129_000, 1)


def test_bolt_historical_gguf_is_only_available_to_existing_assignments():
    key = "nemotron35-bolt-e4b"
    old = "hf:nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB@1db54d5b12533ff1bcaa8e42cf4c667988a1f1be"
    assert old not in {row["key"] for row in artifact_options(MODELS[key])}
    am = ModelAssignment(2, key, 1, 1, 1, 1, "mxfp4", artifact_id=old)
    state = PlannerState(gpus=[GpuPool(1, "H100", 1)], models=[am])
    restored, _ = deserialize_scenario(serialize_scenario(state, None))
    saved = restored.models[0]
    assert saved.artifact_id == old
    assert saved.model.weight_bytes(saved.prec) == 6_180_446_208
    assert saved.model.quantization_profile(saved.prec).source_kind == "historical"
    assert old in {row["key"] for row in artifact_options(saved.model)}
    current = MODELS[key]
    assert current.gpu_weight_bytes("mxfp4") == 6_180_446_624
    assert current.weight_precision_display("mxfp4") == "Q4_K_M"
