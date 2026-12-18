"""Model picker evidence, explicit artifact selection and automatic fallback."""

from uuid import uuid4

import pytest
from app_factory import create_test_app

from data import MODELS, artifact_profiles
from engine.placement.addition import plan_model_add
from planner_service import add_model
from presentation.model_picker import picker_row
from presentation.picker_artifacts import artifact_choices
from scenarios import deserialize_scenario, serialize_scenario
from state import GpuPool, PlannerState
from web import session_store


def one(gpu):
    return PlannerState(gpus=[GpuPool(901, gpu, 1)])


@pytest.mark.parametrize("automatic", [False, True])
def test_published_checkpoint_beats_assumed_fp8_at_equal_device_count(automatic):
    state = one("A100_40")
    model = MODELS["g26"]
    fallback = plan_model_add(state, model, artifact_id="estimate:fp8")
    assert fallback and fallback.fits_now
    plan = plan_model_add(state, model, automatic=automatic)
    assert plan and plan.fits_now and plan.gpu_count == fallback.gpu_count
    assert plan.model.selected_artifact_id.startswith("hf:nvidia/Gemma-4-26B-A4B-NVFP4@")
    row = picker_row(state, model, None, True)
    assert row.published and row.artifact_id == plan.model.selected_artifact_id
    assert "W4A16" in row.conditions


def test_estimated_conversion_is_visible_and_retry_does_not_substitute():
    state = one("RTX3060_12")
    model = MODELS["l8"]
    row = picker_row(state, model, None, True)
    assert row.passes_fit and not row.published and "Estimated conversion" in row.conditions
    options = artifact_choices(state, model)
    default = next(c for c in options if c.default)
    assert default.artifact_id == row.artifact_id and not default.published
    native = next(c for c in options if c.published)
    assert not native.fits
    with pytest.raises(ValueError, match="does not fit"):
        add_model(state, model.key, artifact_id=native.artifact_id)
    assert not state.models


def test_side_by_side_same_precision_options_use_the_chosen_pin_across_roundtrip():
    state = one("H100")
    model = MODELS["qwen38-27b"]
    options = [c for c in artifact_choices(state, model) if "NVFP4" in c.artifact_id]
    assert len(options) == 2 and all(c.fits and c.published for c in options)
    assert len({c.residency for c in options}) == 2
    for option in options:
        trial = one("H100")
        add_model(trial, model.key, artifact_id=option.artifact_id)
        restored, _ = deserialize_scenario(serialize_scenario(trial, None))
        assert restored.models[0].artifact_id == option.artifact_id


def test_artifact_picker_route_respects_scope_and_rejects_foreign_or_retired_ids():
    app = create_test_app()
    client = app.test_client()
    tab = uuid4().hex
    headers = {"X-Tab-ID": tab}
    client.get("/", headers=headers)
    scope = next(key for key in session_store._states if key.endswith(tab))
    state = one("H100")
    session_store._states[scope] = state
    get = "/picker/model/artifacts?panel=A&model_key="
    assert client.get(get + "glm45", headers=headers).status_code == 400  # hidden
    assert client.get(get + "unknown", headers=headers).status_code == 400
    key = "qwen38-27b"
    html = client.get(get + key, headers=headers).text
    selected = next(p for p in artifact_profiles(key) if "QAD" in p.label)
    assert selected.artifact_id in html and selected.source_revision in html
    assert 'hx-post="/model/add"' in html
    payload = {"model_key": key, "panel": "A"}
    for invalid in ("bogus", artifact_profiles("l8")[0].artifact_id, "estimate:bf16"):
        response = client.post(
            "/model/add", headers=headers, data=dict(payload, artifact_id=invalid)
        )
        assert response.status_code == 400 and not state.models
    response = client.post(
        "/model/add", headers=headers, data=dict(payload, artifact_id=selected.artifact_id)
    )
    assert response.status_code == 200 and state.models[0].artifact_id == selected.artifact_id


@pytest.mark.parametrize(
    "key,cap,runtime",
    [
        ("deepseek-v4.1-flash-1214", 95, "TensorFold"),
        ("deepseek-v4-flash", 94, "SparkInfer"),
        ("glm53f", 95, "TensorFold"),
    ],
)
def test_single_spark_threshold_uses_the_same_checkpoint_as_the_preview(key, cap, runtime):
    model = MODELS[key]
    state = one("DGX_SPARK")
    row = picker_row(state, model, None, True)
    first, *others = artifact_choices(state, model)
    assert row.fit_label == f"needs {cap}% cap"
    assert row.artifact_id == first.artifact_id and row.published
    assert runtime in row.conditions and "EXL3" in row.precision_label
    assert ("NVMe" in row.conditions) == (key == "deepseek-v4.1-flash-1214")
    assert not row.passes_fit and not first.fits and not any(c.fits for c in others)
    assert "GB per Spark" in first.explanation and first.setup_source.startswith("https://")
    with pytest.raises(ValueError, match=f"{cap}% gpu_mem_util"):
        add_model(state, key, artifact_id=row.artifact_id)
    assert state.mu == 0.9 and not state.models
    state.mu = cap / 100
    enabled = picker_row(state, model, None, True)
    assert enabled.passes_fit and enabled.artifact_id == row.artifact_id
    add_model(state, key, artifact_id=first.artifact_id)
    assert state.models[0].artifact_id == first.artifact_id


def test_spark_guidance_respects_runtime_and_rank_topology():
    state = one("DGX_SPARK")
    state.profiled_non_kv_gb = 20
    assert "cap" not in picker_row(state, MODELS["glm53f"], None, True).fit_label
    state = PlannerState(gpus=[GpuPool(901, "DGX_SPARK", 4)])
    model = MODELS["amazon-ergo"]
    row = picker_row(state, model, None, True)
    assert row.passes_fit and "TensorFold TP4" in row.conditions and "NVMe" not in row.conditions
    assert model.size_label == "1.1T-A55B"
    assert "NVMe" not in artifact_choices(state, model)[0].setup


@pytest.mark.parametrize(
    "gpu,key,text",
    [
        ("DGX_SPARK", "hy4-flash", "162.51 GB"),
        ("MAC_STUDIO_M4_MAX", "deepseek-v4-pro", "--ssd-streaming"),
        ("RTX3060_12", "nvidia-nemotron-3.5-transcribe-30b-a4b", "n_cpu_moe 40"),
        ("RTX4090", "nvidia-nemotron-3.5-transcribe-30b-a4b", "32,768 tokens"),
    ],
)
def test_reference_deployments_link_to_settings_without_selling_capacity(gpu, key, text):
    client = create_test_app().test_client()
    tab = uuid4().hex
    headers = {"X-Tab-ID": tab}
    client.get("/", headers=headers)
    scope = next(key for key in session_store._states if key.endswith(tab))
    state = one(gpu)
    session_store._states[scope] = state
    model = MODELS[key]
    row = picker_row(state, model, None, not model.is_asr_model)
    assert not row.passes_fit and "in Weights" in row.conditions
    response = client.get("/picker/model/artifacts?panel=A&model_key=" + key, headers=headers)
    assert response.status_code == 200 and text in response.text and "Setup ↗" in response.text
    assert 'hx-post="/model/add"' not in response.text
    assert not state.models
