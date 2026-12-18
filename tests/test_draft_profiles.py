"""Audit regressions for method identity, verifier width and neural draft costs."""

import json
from dataclasses import replace

import pytest
from app_factory import create_test_app

from data import GPUS, MODELS
from domain.efficiency import EfficiencyParams
from engine.inference.decode import _compute_decode_core, optimize_spec_k
from engine.inference.drafting import draft_pass_seconds
from engine.inference.memory import (
    compute_memory,
    draft_cache_bytes,
    draft_state_bytes,
    resident_weights_per_gpu,
    sequence_capacity,
)
from engine.inference.speculation import resolve_spec_runtime
from presentation.series.shared import _label, _spec_chart_selection
from scenarios import deserialize_scenario, serialize_scenario
from state import GpuPool, ModelAssignment, PlannerState


def test_all_selectable_profiles_round_trip_and_charge_one_anchor_in_vllm():
    for model in MODELS.values():
        choices = model.available_spec_profiles
        assert len({p.method for p in choices}) == len(choices), model.key
        for p in choices:
            for runtime in ("generic", "vllm", "sglang"):
                m = replace(model, serving_runtime=runtime)
                spec = resolve_spec_runtime(m, p.method, 0, 0, m.native_precision_key)
                assert spec and spec.profile.method == p.method
                assert spec.profile.label == p.label
                expected = p.verify_anchor_positions if runtime == "sglang" else 1
                assert spec.profile.verify_anchor_positions == expected
                assert spec.k == p.default_k
                assert spec.tau == pytest.approx(1 + sum(spec.prefix_survival))


@pytest.mark.parametrize("runtime,anchor", [("generic", 1), ("vllm", 1), ("sglang", 0)])
def test_legacy_artifact_retains_runner_convention(runtime, anchor):
    am = ModelAssignment(2, "l8", 1, 1, 1, 1, "bf16", serving_runtime=runtime)
    assert am.model.serving_runtime == runtime
    spec = resolve_spec_runtime(am.model, "ngram", 1, 0, am.prec)
    assert spec.profile.verify_anchor_positions == anchor
    assert spec.tau == pytest.approx(1.35)
    assert spec.additional_weight_bytes == 0


@pytest.mark.parametrize("key", ["l8", "mistral-5-flash", "mistral-5-nano"])
def test_ngram_long_context_auto_includes_off(key):
    model = replace(MODELS[key], serving_runtime="vllm", execution_backend="auto")
    g = GPUS["H100" if key == "l8" else "B300"]
    prec, eff = model.native_precision_key, EfficiencyParams()
    args = (model, 1, 1, 8, 1, g, 0.9, 4, prec, 32768, 256, eff)
    base = _compute_decode_core(*args)
    spec = resolve_spec_runtime(model, "ngram", 1, 0, prec)
    draft = _compute_decode_core(*args, spec=spec)
    assert draft.tps < base.tps
    assert draft_pass_seconds(model, g, prec, 1, 1, eff, spec, 8, 32768, 32768, prefill=True) == 0
    selection = optimize_spec_k(
        model,
        "ngram",
        0,
        prec,
        1,
        1,
        1,
        g,
        0.9,
        4,
        [0, 0, 0, 0, 100, 0, 0],
        [0, 2, 1, 0, 0, 0],
        eff,
        probe_concurrency=8,
    )
    assert selection.runtime and not selection.beneficial


@pytest.mark.parametrize(
    "choice,size,tau,layers,heads,width,linear,values",
    [
        ("qwen35-4b", 8_411_502_592, 5.58, 8, 4, 256, 24, 32),
        ("qwen35-08b", 1_504_786_048, 3.92, 6, 2, 256, 18, 16),
        ("llama32-1b", 2_963_410_944, 3.42, 16, 8, 64, 0, 0),
    ],
)
def test_standalone_draft_geometry(choice, size, tau, layers, heads, width, linear, values):
    model = MODELS["qwen38-27b"]
    spec = resolve_spec_runtime(model, choice, 15, 0, "fp8")
    assert spec.additional_weight_bytes == size
    assert spec.tau == pytest.approx(tau)
    state = linear * (values * 128**2 * 4 + 3 * (values + 2 * 16) * 128 * 2)
    assert draft_state_bytes(spec, 1, 1) == state
    assert draft_state_bytes(spec, 1, 8) == state / 8
    for length in (256, 32768):
        kv = length * layers * 2 * heads * width * 2
        assert draft_cache_bytes(spec, length, 1, 1, 0) == kv + state
        assert draft_cache_bytes(spec, length, 1, 8, 0) == kv / heads + state / 8


def test_qwen_selector_and_scenario_replay_distinguish_all_standalone_drafts():
    am = ModelAssignment(2, "qwen38-27b", 1, 1, 1, 1, "bf16")
    payload = serialize_scenario(PlannerState(gpus=[GpuPool(1, "B300", 1)], models=[am]), None)
    payload["panel_a"]["models"][0].update(spec_method="draft_model", spec_k=15)
    client = create_test_app(REQUEST_RATE_LIMIT=100_000).test_client()
    result = client.post("/scenario/import", data={"json": json.dumps(payload)})
    assert result.status_code == 200 and '<option value="qwen35-4b" selected>' in result.text
    for choice, short, tau in (
        ("qwen35-08b", "Qwen 0.8B", "3.92"),
        ("llama32-1b", "Llama 1B", "3.42"),
        ("qwen35-4b", "Qwen 4B", "5.58"),
    ):
        row = client.get("/scenario/export").get_json()["panel_a"]["models"][0]
        html = client.post(
            "/model/spec", data={"panel": "A", "uid": row["uid"], "method": choice, "spec_k": 15}
        )
        assert html.status_code == 200
        assert f'<option value="{choice}" selected>' in html.text
        assert f'<span class="lbl">{short}</span>' in html.text
        assert f"τ≈{tau}" in html.text
        exported = client.get("/scenario/export").get_json()
        restored, _ = deserialize_scenario(exported)
        assignment = restored.models[0]
        assert assignment.spec_method == choice
        runtime, meta = _spec_chart_selection(restored, assignment, assignment.model)
        assert runtime.profile.method == choice and meta["spec_method"] == choice
        assert short in _label(assignment, assignment.model, spec_meta=meta)
        result = client.post(
            "/api/v1/calculate", json={"scenario": exported, "include": ["report"]}
        )
        assert result.status_code == 200
        assert f"tau ~{tau}" in result.get_json()["report"]


def test_asr_dflash_is_unavailable_in_card_imports_and_api():
    am = ModelAssignment(2, "sov-transcribe-1", 1, 1, 1, 1, "bf16")
    payload = serialize_scenario(PlannerState(gpus=[GpuPool(1, "B300", 1)], models=[am]), None)
    payload["panel_a"]["models"][0].update(spec_method="dflash", spec_k=15)
    restored, _ = deserialize_scenario(payload)
    assert (restored.models[0].spec_method, restored.models[0].spec_k) == ("off", 0)
    client = create_test_app(REQUEST_RATE_LIMIT=100_000).test_client()
    html = client.post("/scenario/import", data={"json": json.dumps(payload)})
    assert html.status_code == 200 and "DFlash is unavailable for ASR" in html.text
    invalid = client.post("/api/v1/calculate", json={"scenario": payload})
    assert invalid.status_code == 400 and "spec_method" in invalid.get_json()["error"]


@pytest.mark.parametrize("key", ["lfm2.5-1.2b-instruct", "lfm2.5-2.6b", "lfm2.5-8b-a1b"])
def test_liquid_dspark_full_attention_and_prompt_projections(key):
    m = MODELS[key]
    s = resolve_spec_runtime(m, "dspark", 9, 0, "bf16")
    assert draft_cache_bytes(s, 32768, 1, 1, 0) == 335_544_320
    assert draft_cache_bytes(s, 32768, 1, 16, 0, read=True) == 335_544_320 / 8
    assert draft_cache_bytes(s, 32768, 2, 2, 0) == 3 * 2 * 4 * 64 * 2 * 32768
    assert s.weight_reads(m, 32768, prefill=True) == 2 * (5 * 2048**2 + 5 * 2 * 2048 * 8 * 64)


@pytest.mark.parametrize("prec", ["mxfp4", "nvfp4"])
def test_deepseek_dspark_shares_residency_and_only_seeds_projected_kv(prec):
    model = MODELS["deepseek-v4-flash"]
    spec = resolve_spec_runtime(model, "dspark", 7, 0, prec)
    assert spec.profile.draft_layers == 3 and spec.additional_weight_bytes == 0
    assert spec.profile.exact_weight_bytes == 10_862_838_300
    for tp in (1, 8):
        assert resident_weights_per_gpu(model, tp, 1, prec, spec) == resident_weights_per_gpu(
            model, tp, 1, prec
        )
        assert draft_cache_bytes(spec, 131072, 1, tp, 0) == 3 * 128 * 512 * 2
    assert spec.weight_reads(model, 4096, prefill=True) == 56_637_824
    assert spec.draft_active_params == 1_467_918_183
    assert spec.draft_weight_bytes == 1_828_701_212
    assert spec.weight_reads(model, 7) == pytest.approx(
        spec.draft_weight_bytes + 6 * 512 + 10_267_656_192 * (250 / 256) * (1 - (250 / 256) ** 6)
    )
    # Making bandwidth unlimited isolates the exact prompt projection work.
    g = replace(GPUS["B300"], bw=1e30, planner_bw=None)
    eff = EfficiencyParams()
    time = draft_pass_seconds(model, g, prec, 1, 1, eff, spec, 2, 32768, 128, prefill=True)
    assert time == pytest.approx(2 * 56_628_736 * 2 * 128 / (g.bf16 * eff.comp_eff))


@pytest.mark.parametrize(
    "key",
    [
        "q35",
        "glm45a",
        "glm45",
        "glm46",
        "glm47",
        "glm47f",
        "glm53f",
        "minimax3",
        "mimo-v2.5-pro",
        "mimo-v2.5",
    ],
)
def test_routed_draft_residency_and_traffic_are_independent(key):
    m = MODELS[key]
    s = resolve_spec_runtime(m, "mtp", 0, 0, m.native_precision_key)
    assert 0 < s.draft_weight_bytes < s.additional_weight_bytes
    assert s.weight_reads(m, 1) == s.draft_weight_bytes
    assert s.weight_reads(m, 1) < s.weight_reads(m, 8) < s.weight_reads(m, 4096)
    assert s.weight_reads(m, 4096) == pytest.approx(s.additional_weight_bytes)
    assert s.weight_reads(m, 8, prefill=True) == s.weight_reads(m, 8)


def test_independent_context_and_recurrent_memory_slope():
    m, g, eff = MODELS["qwen38-27b"], GPUS["B300"], EfficiencyParams()
    llama = resolve_spec_runtime(m, "llama32-1b", 15, 0, "bf16")
    small = resolve_spec_runtime(m, "qwen35-08b", 15, 0, "bf16")

    def memory(spec):
        return compute_memory(m, 1, 1, g, 0.9, 4, "bf16", eff, spec)

    assert memory(small).kv_per_token - memory(None).kv_per_token == 6 * 2 * 2 * 256 * 2
    assert llama.supports_context(131072)
    assert not llama.supports_context(131073)
    assert sequence_capacity(m, 131073, "bf16", 1, 1, llama, memory(llama), eff) == 0
    assert sequence_capacity(m, 131073, "bf16", 1, 1, small, memory(small), eff) > 0


def test_nemotron_draft_sliding_history_and_lookup_traffic():
    m = MODELS["nemotron35-lightning"]
    spec = resolve_spec_runtime(m, "dspark", 7, 0, "nvfp4")
    assert spec.additional_weight_bytes == 1_349_045_200
    assert draft_cache_bytes(spec, 65_536, 1, 1, 0) == 6 * 1024 * 2 * 2 * 128 * 2
    assert spec.weight_reads(m, 512, prefill=True) == 40_907_524
    assert spec.weight_reads(m, 7) - spec.weight_reads(m, 1) == 6 * 2 * (2688 + 512)


def test_all_nonhybrid_neural_drafters_budget_prefill_and_decode():
    g, eff = GPUS["B300"], EfficiencyParams()
    for model in MODELS.values():
        if model.hybrid_moe:
            continue
        prec = model.native_precision_key
        for p in model.available_spec_profiles:
            if p.method == "ngram":
                continue
            spec = resolve_spec_runtime(model, p.method, 0, 0, prec)
            args = (model, g, prec, 1, 1, eff, spec, 1)
            assert draft_pass_seconds(*args, 4096, 4096, prefill=True) > 0, model.key
            assert draft_pass_seconds(*args, 4096, 1) > 0, model.key


def test_standalone_prefill_attends_to_the_cached_prefix():
    m, eff = MODELS["qwen38-27b"], EfficiencyParams()
    g = replace(GPUS["B300"], bw=1e30, planner_bw=None)
    spec = resolve_spec_runtime(m, "llama32-1b", 15, 0, "bf16")
    args = (m, g, "bf16", 1, 1, eff, spec, 1)
    warm = draft_pass_seconds(*args, 8192, 128, prefill=True)
    cold = draft_pass_seconds(*args, 128, 128, prefill=True)
    assert warm - cold == pytest.approx(
        4 * 16 * 32 * 64 * 128 * (8192 - 128) / (g.bf16 * eff.comp_eff)
    )


def test_draft_pipeline_uses_whole_layers_and_keeps_prompt_state_for_one_output():
    m = MODELS["g31"]
    s = resolve_spec_runtime(m, "eagle3", 0, 0, "bf16")
    assert s.profile.draft_layers == 1
    assert resident_weights_per_gpu(m, 1, 4, "bf16", s) == pytest.approx(
        m.gpu_weight_bytes("bf16") / 4 + s.additional_weight_bytes
    )
    eff = EfficiencyParams()
    assert compute_memory(m, 1, 4, GPUS["A10"], 0.9, 4, "bf16", eff, s) is None
    m = MODELS["qwen38-27b"]
    s = resolve_spec_runtime(m, "qwen35-4b", 15, 0, "bf16")

    def slots(n):
        return _compute_decode_core(
            m, 1, 1, 1, 1, GPUS["B300"], 0.9, 4, "bf16", 8192, n, eff, spec=s
        ).max_slots

    assert slots(2) <= slots(1) <= slots(2) + 1
