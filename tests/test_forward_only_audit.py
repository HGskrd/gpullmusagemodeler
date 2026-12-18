"""Reproduce the 2026-12-18 embedding and decision audit with no network calls."""

from dataclasses import replace

import pytest
from app_factory import create_test_app
from flask import render_template

from application.mutations import apply_task_preset
from data import GPUS, MODELS, OPEN_MODEL_ARCHITECTURE_SOURCES, Bucket, artifact_options
from domain.efficiency import EfficiencyParams
from engine.inference.communication import communication_breakdown
from engine.inference.decision import compute_decision
from engine.inference.embedding import (
    compute_embedding,
    compute_embedding_distribution,
    embedding_scratch_bytes_per_input,
)
from engine.inference.execution import model_gpu_flops
from engine.market.capacity import native_deployment_capacity
from engine.market.demand import project_workload_profile
from engine.placement.eligibility import model_serves_project
from engine.placement.formats import auto_configured_model
from presentation.charts import chart_embedding_throughput
from presentation.model_cards import get_model_info
from scenarios import deserialize_scenario, serialize_scenario
from state import GpuPool, ModelAssignment, PlannerState, _add_project_from_preset
from web.helpers import _template_context

FORWARD_KEYS = [k for k, m in MODELS.items() if m.embedding_profile or m.decision_profile]
GPU = GPUS["H100"]
EFF = EfficiencyParams(overhead=0, paged_oh=0)


def run(model, seq=512, pp=1, gpu=GPU, batch=1, **kwargs):
    function = compute_embedding if model.embedding_profile else compute_decision
    return function(model, (1, pp, 1), batch, seq, gpu, 0.9, 4, "bf16", EFF, **kwargs)


@pytest.mark.parametrize("key", FORWARD_KEYS)
def test_traversal_includes_every_stage_while_rate_uses_filled_interval(key):
    model = auto_configured_model(MODELS[key], "bf16")
    profile = model.embedding_profile or model.decision_profile
    assert profile.max_sequence_length == model.max_context_tokens
    if key != "cohere-embed-v4-0":  # undisclosed managed backbone
        assert (
            0
            < profile.vocab_size * model.hidden_size
            < (profile.text_params or model.active_params)
        )
    # The two 35B checkpoints exceed the one-H100 weight budget.
    gpu = GPUS["H200"] if model.gpu_weight_bytes("bf16") > 68e9 else GPU
    one, four = run(model, gpu=gpu), run(model, pp=4, gpu=gpu)
    assert one.service_time == one.batch_interval
    seq = min(512, profile.max_sequence_length)
    comm = communication_breakdown(model, 1, 4, seq, seq, gpu, EFF)
    assert four.service_time == pytest.approx(one.service_time + comm.pp_boundary)
    assert four.batch_interval < four.service_time
    assert four.rps == pytest.approx(1 / four.batch_interval, abs=0.005)
    assert (
        run(replace(model, cache_precision="fp8"), gpu=gpu).max_batch
        == run(replace(model, cache_precision="bf16"), gpu=gpu).max_batch
    )
    if model.embedding_profile:
        # A distribution of identical requests must not take a second timing path.
        mixed = compute_embedding_distribution(
            model, (1, 4, 1), 1, [1], [Bucket(512, "", "")], gpu, 0.9, 4, "bf16", EFF
        )
        assert mixed == four
    else:
        assert four.output_tokens == 0
        assert run(model, seq=profile.max_sequence_length + 1, gpu=gpu) is None


@pytest.mark.parametrize("key", ["denseon", "startlux-decision-v1.1-0.8b-instant"])
def test_tp_collectives_on_every_stage_and_dp_request_rate(key):
    model = MODELS[key]
    function = compute_embedding if model.embedding_profile else compute_decision

    def sample(pp, dp):
        return function(model, (2, pp, dp), dp, 256, GPU, 0.9, 4, "bf16", EFF)

    one, four, dual = sample(1, 1), sample(4, 1), sample(4, 2)
    boundary = communication_breakdown(model, 2, 4, 256, 256, GPU, EFF).pp_boundary
    assert four.service_time == pytest.approx(one.service_time + boundary)
    assert dual.service_time == pytest.approx(four.service_time)
    assert dual.rps == pytest.approx(2 * four.rps, abs=0.02)


@pytest.mark.parametrize("key", ["denseon", "startlux-decision-v1.1-0.8b-instant"])
def test_economics_books_filled_rate_and_never_charges_pipeline_depth_twice(key):
    assignment = ModelAssignment(2, key, 1, 4, 1, 1, "bf16", pp=4)
    state = PlannerState(gpus=[GpuPool(1, "H100", 4)], models=[assignment])
    daily, peak = native_deployment_capacity(state, assignment, GPU, {"in_len": 512})
    assert daily == pytest.approx(peak * 512 * 86400)
    function = compute_embedding if assignment.model.embedding_profile else compute_decision
    single = function(
        assignment.model, (1, 4, 1), 1, 512, GPU, 0.9, 4, "bf16", state.prefill_efficiency
    )
    assert peak >= single.rps > 1 / single.service_time


@pytest.mark.parametrize(
    "key,dtype,elements",
    [
        ("denseon", "F32", 149_014_272),
        ("modernbert-embed-base", "F32", 149_014_272),
        ("lateon", "F32", 149_015_808 + 4 * 768 * 1536 + 768 * 128),
        ("mxbai-edge-colbert-v0-17m", "F32", 16_797_952 + 256 * 512 + 512 * 48),
        ("mxbai-edge-colbert-v0-32m", "F32", 31_883_904 + 384 * 768 + 768 * 768 + 768 * 64),
        ("mxbai-embed-large-v1", "F16", 335_141_888),
        ("mxbai-embed-2d-large-v1", "F16", 335_141_888),
        ("mxbai-embed-xsmall-v1", "F16", 24_089_472),
        ("deepset-mxbai-embed-de-large-v1", "F16", 487_066_624),
        ("kalm-mini-it-v15", "F32", 494_032_768),
        ("pplx-embed-v1-0.6b", "F32", 596_049_920),
        ("pplx-embed-v1-4b", "F32", 4_022_468_096),
        ("pplx-embed-v1-late-0.6b", "F32", 595_778_560 + 128 * 1024),
        ("pplx-embed-v2-late-0.6b", "F32", 594_321_600 + 128 * 1024),
        ("pplx-embed-v2-late-9b", "F32", 8_392_695_024 + 128 * 4096),
        ("nvidia-nemotron-3-embed-8b", "BF16", 7_952_683_008),
        ("nvidia-nemotron-3-embed-1b", "BF16", 1_140_918_272),
        ("embeddinggemma-2", "BF16", 744_371_512 + 480),
    ],
)
def test_native_inventory_and_bf16_cast_are_distinct(key, dtype, elements):
    model = MODELS[key]
    artifact = model.quantization_profile("bf16")
    assert artifact.source_revision == OPEN_MODEL_ARCHITECTURE_SOURCES[key].revision
    assert artifact.storage_format_counts == {dtype: elements}
    assert artifact.captured_at == "2026-12-18"
    assert (
        model.weight_bytes("bf16")
        == model.gpu_weight_bytes("bf16")
        == elements * (4 if dtype == "F32" else 2)
    )
    if dtype != "BF16":
        assert model.weight_precision_display("bf16") == {"F32": "FP32", "F16": "FP16"}[dtype]
        cast = next(o for o in artifact_options(model) if o["key"] == "estimate:bf16")
        assert not cast["native"]
        converted = auto_configured_model(model, "bf16", cast["key"])
        assert converted.weight_precision_display("bf16") == "BF16"
        assert converted.gpu_weight_bytes("bf16") == cast["checkpoint_bytes"] == elements * 2


def test_native_nomic_active_storage_does_not_inherit_matrix_precision():
    model = MODELS["nomic-embed-text-v2-moe"]
    auto = auto_configured_model(model, "bf16")
    assert auto.gpu_weight_bytes("bf16") == 475_292_928 * 4
    for view in (model, auto):
        assert view.active_weight_bytes("bf16", "prefill") == 305_423_616 * 4
        assert model_gpu_flops(GPU, view, "bf16") == GPU.bf16
    assert (
        auto_configured_model(model, "bf16", "estimate:bf16").active_weight_bytes("bf16", "prefill")
        == 305_423_616 * 2
    )


def test_gemma_charges_only_language_blocks_and_gathers_one_row_per_token():
    model = MODELS["embeddinggemma-2"]
    seq = 2048
    # Pinned language_model tensors, including PLE and the token-wise projection.
    linear = 2 * (130_099_224 + 6_291_968 + 393_216 + 512) * seq
    attention = 4 * seq * (20 * 4 * 256 * 1025 + 4 * 4 * 512 * seq)
    seconds = (linear + attention) / (GPU.bf16 * EFF.comp_eff)
    seconds += (seq * 512 * 2 + 768 * 4) / (GPU.effective_bw * EFF.bw_eff)
    assert run(model, seq=seq).service_time == pytest.approx(seconds)
    assert run(model, seq=1).service_time == pytest.approx(
        ((271_002_648 - 262_144 * 512 + 512) * 2 + 768 * 4) / (GPU.effective_bw * EFF.bw_eff),
        rel=1e-6,
    )


def test_specter3_eager_peak_and_mixed_batches_must_fit_the_longest_input():
    model = MODELS["specter3-small"]
    scratch = embedding_scratch_bytes_per_input(model, 32768, "bf16")
    assert 42e9 < scratch < 46e9
    assert run(model, 32768, gpu=GPUS["RTX4090"]) is None
    assert run(model, 32768, gpu=GPUS["A100"]).max_batch == 1
    assert run(model, 4096, gpu=GPUS["RTX4090"]) is not None
    buckets = [Bucket(512, "", ""), Bucket(32768, "", "")]
    assert (
        compute_embedding_distribution(
            model, (1, 1, 1), 1, [99, 1], buckets, GPUS["RTX4090"], 0.9, 4, "bf16", EFF
        )
        is None
    )


@pytest.mark.parametrize(
    "key,query,default,extended",
    [
        ("mxbai-edge-colbert-v0-17m", 48, 512, 32_000),
        ("mxbai-edge-colbert-v0-32m", 48, 512, 32_000),
        ("pplx-embed-v1-late-0.6b", 32, 512, 32_768),
        ("specter3-late", 4096, 4096, 8192),
        ("kalm-mini-it-v15", 512, 512, 32_768),
    ],
)
def test_wrapper_limits_clip_work_and_vectors_together(key, query, default, extended):
    model = MODELS[key]
    assert run(model, 65536, query=True).seq_len == query
    normal = run(model, 65536)
    assert normal == run(model, default)
    longer = run(model, 65536, extended_context=True)
    assert longer.seq_len == extended
    assert longer.service_time > normal.service_time
    assert (
        compute_embedding_distribution(
            model,
            (1, 1, 1),
            1,
            [1],
            [Bucket(65536, "", "")],
            GPU,
            0.9,
            4,
            "bf16",
            EFF,
            extended_context=True,
        )
        == longer
    )
    if model.embedding_profile.supports_late_interaction:
        assert normal.vectors_per_input == default
        assert longer.vectors_per_input == extended
        masked = run(model, extended, extended_context=True, masked_tokens=19)
        assert masked.vectors_per_input == extended - 19
        assert (
            masked.output_bytes_per_input
            == (extended - 19) * model.embedding_profile.output_dim * 4
        )


def test_query_preset_clips_chart_and_card_but_economics_rejects_overflow():
    key = "mxbai-edge-colbert-v0-17m"
    assignment = ModelAssignment(2, key, 1, 1, 1, 1, "bf16")
    state = PlannerState(
        gpus=[GpuPool(1, "H100", 1)],
        models=[assignment],
        projects=[],
        embedding_doc_pre="Query",
        embedding_doc_dist=[0, 100, 0, 0, 0, 0, 0],
    )
    info = get_model_info(state, assignment)["embedding"]
    assert info["doc_distribution"][0]["clipped_length"] == info["sample"].seq_len == 48
    assert chart_embedding_throughput(state, [1])[0]["data"][0]["vectors_per_input"] == 48
    project = _add_project_from_preset(state, "search_queries")
    assert not model_serves_project(assignment.model, project)
    profile = project_workload_profile(project, {})
    assert native_deployment_capacity(state, assignment, GPU, profile) == (0, 0)
    assert native_deployment_capacity(state, assignment, GPU, {"in_len": 64})[0] > 0


def test_explicit_serving_cast_survives_scenario_round_trip():
    assignment = ModelAssignment(2, "denseon", 1, 1, 1, 1, "bf16", artifact_id="estimate:bf16")
    state = PlannerState(gpus=[GpuPool(1, "H100", 1)], models=[assignment])
    restored, _ = deserialize_scenario(serialize_scenario(state, None))
    assert restored.models[0].artifact_id == "estimate:bf16"
    assert restored.models[0].model.gpu_weight_bytes("bf16") == 149_014_272 * 2


def test_extended_preset_is_explicit_persistent_and_visible_in_the_planner():
    key = "specter3-late"
    state = PlannerState(
        gpus=[GpuPool(1, "H100", 1)],
        models=[ModelAssignment(2, key, 1, 1, 1, 1, "bf16")],
        mode="embedquality",
        projects=[],
    )
    apply_task_preset(state, "Long doc")
    assert get_model_info(state, state.models[0])["embedding"]["p99_seq_len"] == 4096
    apply_task_preset(state, "Extended")
    state, _ = deserialize_scenario(serialize_scenario(state, None))
    assignment = state.models[0]
    info = get_model_info(state, assignment)
    assert info["embedding"]["sample"].vectors_per_input == 8192
    assert chart_embedding_throughput(state, [1])[0]["data"][0]["seq_len"] == 8192
    app = create_test_app()
    with app.test_request_context():
        html = render_template(
            "partials/model_row.html",
            state=state,
            panel="A",
            am=assignment,
            m=assignment.model,
            info=info,
            **_template_context(),
        )
        assert "Extended" in html and "upper bound before token masking" in html
        assert "KV cache for" not in html
    with app.test_client() as client:
        rows = client.get("/api/v1/catalog").get_json()["models"]
        row = next(r for r in rows if r["key"] == key)
        assert row["max_context_tokens"] == row["embedding_profile"]["max_sequence_length"] == 4096
        assert row["embedding_profile"]["extended_sequence_length"] == 8192


@pytest.mark.parametrize("key", ["pplx-decider-v1.3", "pplx-decider-flash-v1.3"])
def test_locate_adapter_stays_resident_but_its_work_depends_on_the_primitive(key):
    model = MODELS[key]
    profile = model.decision_profile
    counts = model.quantization_profile("bf16").storage_format_counts
    assert counts["F32"] == profile.locate_params
    assert model.gpu_weight_bytes("bf16") == counts["BF16"] * 2 + counts["F32"] * 4
    choice = run(model, 2048)
    locate = run(model, 2048, task_primitive="span_extraction")
    assert locate.service_time > choice.service_time
    joint = run(model, 2048, task_primitive="span_extraction", questions_per_request=8)
    assert joint.max_batch < choice.max_batch
    assert joint.service_time == pytest.approx(locate.service_time)


@pytest.mark.parametrize(
    "key", ["nomic-embed-text-v2-moe", "mapika-decider-35b-a3b", "startlux-decision-v1-35b-a3b"]
)
def test_forward_expert_weight_reads_grow_with_distinct_routes(key):
    model = auto_configured_model(MODELS[key], "bf16")
    g = GPUS["H200"]
    single = run(model, seq=1, gpu=g)
    many = run(model, seq=128, gpu=g)
    assert many.service_time > 2 * single.service_time
    inactive = model.gpu_weight_bytes("bf16") - model.active_weight_bytes("bf16", "prefill")
    prob = 1 - (1 - model.moe_active_experts / model.moe_routed_experts) ** 127
    assert many.service_time >= inactive * prob / (g.effective_bw * EFF.bw_eff)


def test_packed_embedding_requires_room_for_each_individual_input():
    m = auto_configured_model(MODELS["nvidia-nemotron-3-embed-8b"], "bf16")
    buckets = [Bucket(512, "", ""), Bucket(32768, "", "")]
    args = GPUS["A30"], 0.85, 4, "bf16", EfficiencyParams()
    assert compute_embedding(m, (1, 1, 1), 1, 512, *args)
    assert compute_embedding(m, (1, 1, 1), 1, 32768, *args) is None
    assert compute_embedding_distribution(m, (1, 1, 1), 1, [99, 1], buckets, *args) is None


def test_low_rate_embedding_capacity_stays_positive():
    m = auto_configured_model(MODELS["pplx-embed-v2-context-0.6b"], "bf16")
    r = run(m, 262144, gpu=GPUS["RTX3060_12"])
    assert 0 < r.rps < 0.01 and r.rps == pytest.approx(1 / r.service_time)
    assert r.vectors_per_second > 0 and r.output_mb_s > 0
