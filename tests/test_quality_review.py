"""Numerical checks for the December release evidence and transfer boundaries."""

from dataclasses import replace

import pytest
from app_factory import create_test_app

from data import GPUS, MODELS, artifact_options
from data.quality import (
    AA_QUALITY_PLACEHOLDER,
    MODEL_DOMAIN_QUALITY_ANCHORS,
    effective_quality,
    model_profile_quality,
    quality_evidence,
)
from data.quality_review import DOMAIN_RESULTS, RELEASE_SCORES, UNMATCHED_EVIDENCE
from domain.configuration import PlannerState
from domain.hardware import add_gpu
from domain.project import Project
from engine.placement.eligibility import model_serves_project
from planner_service import add_model
from presentation.benchmark_reference import runtime_reference
from presentation.model_cards import get_model_info
from presentation.reports import format_projection_report
from presentation.series.embedding import chart_embedding_quality
from scenarios import serialize_scenario

# Artificial Analysis Intelligence Index v5.0.2, checked 2026-12-18.
NEW_SCORES = {
    "beam-1.0-501b-a23b": 18,
    "gpt-oss-120b": 4,
    "hy4": 35,
    "inkling-2-mini": 20,
    "inkling-2-small": 31,
    "kimi-k3.1-pro": 47,
    "lfm3-1.7b": 6,
    "lfm3-vl-2b": 2,
    "ling32-air": 23,
    "minimax-m3.1-flash": 29,
    "mistral-large-4": 26,
    "muse-spark-open-816b-a42b": 25,
    "nanbeige43-33b": 20,
    "nemotron35-super-vl": 14,
}
BONSAI = "ternary-bonsai-2.5-27b"


def _state(key, gpu="H100"):
    state = PlannerState()
    add_gpu(state, gpu, 1)
    add_model(state, key)
    return state


@pytest.mark.parametrize("key,score", NEW_SCORES.items())
def test_source_score_survives_floor_and_only_routing_is_discounted(key, score):
    m = MODELS[key]
    evidence = quality_evidence(m)
    release = evidence["release"]
    assert release["score"] == score
    assert release["version"] == "5.0.2" and release["checked"] == "2026-12-18"
    assert release["source"] in m.architecture_note
    assert not evidence["placeholder"] and release["local_transfer"]
    assert m.quality_confidence == 0.65
    assert m.token_efficiency == 1 and not release["token_efficiency_calibrated"]
    assert m.quality == pytest.approx(0.30 + max(0, score - 7) * 0.65 / 53)
    assert evidence["routing_quality"] == pytest.approx(m.quality - 0.042)


def test_review_coverage_and_no_credit_for_mismatched_results():
    assert {
        k for k, row in RELEASE_SCORES.items() if row.checked == "2026-12-18"
    } == NEW_SCORES.keys()
    assert not AA_QUALITY_PLACEHOLDER.intersection(RELEASE_SCORES)
    assert len(AA_QUALITY_PLACEHOLDER) == 27
    assert len(AA_QUALITY_PLACEHOLDER & DOMAIN_RESULTS.keys()) == 22
    assert sum(map(len, DOMAIN_RESULTS.values())) == 54
    assert AA_QUALITY_PLACEHOLDER - MODEL_DOMAIN_QUALITY_ANCHORS.keys() == UNMATCHED_EVIDENCE.keys()
    for key in AA_QUALITY_PLACEHOLDER:
        model = MODELS[key]
        assert effective_quality(model) == pytest.approx(0.38)
        assert not model.quality_confidence
        evidence = quality_evidence(model)
        assert evidence["placeholder"] and "release" not in evidence
        if key in UNMATCHED_EVIDENCE:
            assert not evidence["domains"]
            assert evidence["unmatched"]["reason"] and "/blob/" in evidence["unmatched"]["source"]


@pytest.mark.parametrize(
    "key,domain,score",
    [
        ("dory1-4b-2loop", "reasoning", 72.41),
        ("ms32", "reasoning", 46.13),
        ("nemotron35-bolt-74b", "reasoning", 86.43),
        ("gpt-oss-20b", "reasoning", 71.5),
        ("ling31-flash-560b-a25b", "coding", 88.5),
        ("ternary-bonsai-2-2b", "vision", 50.23),
        ("ternary-bonsai-2-4b", "reasoning", 63.84),
        ("ternary-bonsai-2-9b", "vision", 68.73),
        ("apertus15-8b", "vision", 55),
        ("apertus15-70b", "vision", 53.6),
    ],
)
def test_domain_specific_measurements_never_change_unrelated_work(key, domain, score):
    m = MODELS[key]
    q = score / 100 - 0.03
    assert effective_quality(m, domain) == pytest.approx(q)
    assert effective_quality(m, "multilingual") == effective_quality(m) == 0.38
    assert model_profile_quality(m, {domain: 1, "general": 1}) == pytest.approx((0.38 * q) ** 0.5)


def test_eligibility_respects_general_and_task_evidence():
    project = Project(1, "Chat", 0.4, 1_000_000, 20.0, min_success_rate=0.5)
    assert model_serves_project(MODELS["kimi-k3.1-pro"], project)
    dory = MODELS["dory1-4b-2loop"]
    assert not model_serves_project(dory, project)
    assert model_serves_project(dory, replace(project, quality_weights={"reasoning": 1}))
    assert not model_serves_project(dory, replace(project, quality_weights={"vision": 1}))


@pytest.mark.parametrize(
    "size,layers,ff,decision_params,resident,mmmlu",
    [
        ("8b", 40, 12800, 8_578_482_176, 17_554_128_920, 64.84),
        ("30b", 64, 32768, 29_427_777_536, 59_980_955_672, 73.71),
    ],
)
def test_granite_chat_skips_adapter_work_but_keeps_both_banks(
    size, layers, ff, decision_params, resident, mmmlu
):
    key = "granite-switch-4.1-" + size
    chat, decision = MODELS[key], MODELS[key + "-decision"]
    # Independent shape sum. One tied vocabulary table includes three control rows.
    h = 4096
    base = layers * (h * (2 * h + 2 * 8 * 128 + 3 * ff) + 2 * h) + h + 100355 * h
    assert chat.active_weight_params == chat.active_params == base
    assert decision.active_weight_params == decision.active_params == decision_params
    assert chat.weight_bytes("bf16") == decision.weight_bytes("bf16") == resident
    assert chat.active_weight_bytes("bf16") == base * 2 < decision.active_weight_bytes("bf16")
    assert effective_quality(chat, "multilingual") == pytest.approx(mmmlu / 100 - 0.054)
    assert decision.key not in MODEL_DOMAIN_QUALITY_ANCHORS


def test_hosted_metrics_do_not_establish_a_local_checkpoint():
    assert MODELS["mm31"].local_capacity_proxy and MODELS["mm31"].quality_confidence == 0.5
    state = _state("cohere-embed-v4-0")
    assert state.models[0].model.local_capacity_proxy
    point = chart_embedding_quality(state)[0]["data"][0]
    assert point["quality"] == point["y"] == 0.77
    assert not point["placeholder"] and not point["uses_decontaminated_beir"]
    assert "ViDoRe V3" in point["quality_metric"]
    assert "https://cohere.com/blog/embed-5" in point["source"]
    assert "hypothetical" in format_projection_report(state, None)


@pytest.mark.parametrize(
    "gpu,pp,tg",
    [
        ("A100", 1405, 107),
        ("B200", 3228, 192),
        ("H100", 2987, 186),
        ("H200", 2962, 189),
        ("RTX4090", 3452, 112),
        ("RTX5090", 4198, 163),
        ("L40S", 3018, 95),
    ],
)
def test_bonsai_plain_probes_are_separate_and_do_not_mutate_forecasts(gpu, pp, tg):
    state = _state(BONSAI, gpu)
    before = serialize_scenario(state, None)
    ref = get_model_info(state, state.models[0])["runtime_reference"]
    assert ref["prefill_2048"]["published_tps"] == pp
    assert ref["decode_128"]["published_tps"] == tg
    assert ref["gpu"] == gpu
    assert ref["source"].endswith("/README.md#plain-decoding")
    assert ref["summary"] in format_projection_report(state, None)
    assert serialize_scenario(state, None) == before


def test_bonsai_probe_recomputes_estimate_only_and_excludes_other_setups():
    state = _state(BONSAI)
    am = state.models[0]
    gpu = GPUS["H100"]
    baseline = runtime_reference(state, am, gpu)
    assert baseline["prefill_2048"]["estimated_tps"] == pytest.approx(11626, rel=0.001)
    assert baseline["decode_128"]["estimated_tps"] == pytest.approx(393.52, abs=0.1)
    state.decode_bw_eff = 0.45
    adjusted = runtime_reference(state, am, gpu)
    assert adjusted["decode_128"]["published_tps"] == 186
    assert adjusted["decode_128"]["estimated_tps"] < 300
    assert adjusted["prefill_2048"] == baseline["prefill_2048"]
    mlx = next(a["key"] for a in artifact_options(MODELS[BONSAI]) if "mlx" in a["key"])
    for other in (
        replace(am, artifact_id=mlx),
        replace(am, spec_method="ngram"),
        replace(am, serving_runtime="vllm"),
        replace(am, execution_backend="expanded"),
        replace(am, kv_precision="fp8"),
        replace(am, gpu_count=2, tp=2),
        replace(am, prefill_pp=2),
        replace(am, gpu_count=0),
    ):
        assert runtime_reference(state, other, gpu) is None
    assert runtime_reference(state, am, GPUS["B300"]) is None
    assert runtime_reference(state, am, None) is None


def test_api_keeps_raw_evidence_separate_from_routing_and_capacity():
    client = create_test_app().test_client()
    entries = {row["key"]: row for row in client.get("/api/v1/catalog").get_json()["models"]}
    gpt = entries["gpt-oss-120b"]["quality_evidence"]
    assert gpt["release"]["score"] == 4 and gpt["routing_quality"] == pytest.approx(0.258)
    assert gpt["domains"]["reasoning"]["raw_score"] == 80.1
    assert "quality_evidence" not in entries["granite-switch-4.1-8b-decision"]
    assert entries["cohere-embed-v4-0"]["embedding_metric"]["value"] == 0.77
    state = _state(BONSAI)
    response = client.post("/api/v1/calculate", json={"scenario": serialize_scenario(state, None)})
    assert response.status_code == 200
    diagnostic = response.get_json()["results"]["panel_a"]["models"][0]
    assert diagnostic["runtime_reference"] == runtime_reference(
        state, state.models[0], GPUS["H100"]
    )
