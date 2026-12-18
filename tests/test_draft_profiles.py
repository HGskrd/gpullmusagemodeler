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


@pytest.mark.parametrize("mode", ["userpareto", "usercapacity"])
@pytest.mark.parametrize("key", ["deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"])
def test_dspark_auto_matches_the_best_feasible_choice_at_each_user_count(mode, key):
    from presentation.chart_payload import _build_chart_payload
    from presentation.model_cards import get_model_info

    am = ModelAssignment(2, key, 1, 8, 8, 1, "mxfp4", spec_method="dspark")
    (draft_profile,) = am.model.available_spec_profiles
    native = am.model.quantization_profile(am.prec)
    assert (
        draft_profile.source
        == f"https://huggingface.co/{native.source_repo}/tree/{native.source_revision}"
    )
    assert draft_profile.weights_in_target and draft_profile.exact_weight_bytes == 7_932_874_632
    calibrated = key.endswith("-1214")
    depths = (3, 4, 5) if calibrated else (5,)
    assert draft_profile.supported_ks == depths
    state = PlannerState(
        mode=mode,
        gpus=[GpuPool(1, "H100", 16)],
        models=[am, replace(am, uid=3, spec_method="off")],
    )
    fixed = replace(
        state,
        gpus=[GpuPool(1, "H100", 8 * len(depths))],
        models=[replace(am, uid=k, spec_k=k) for k in depths],
    )
    auto, off, *forced = _build_chart_payload(state, fixed)["datasets"]
    assert auto["draft_label"] == "DSpark Auto"
    assert [ds["draft_label"] for ds in forced] == [f"DSpark k={k}" for k in depths]
    assert "spec_disclosure" not in off
    assert get_model_info(state, am)["spec"]["active"] == calibrated
    assert (am.spec_method, am.spec_k) == ("dspark", 0)

    drafts = {}
    for k, ds in zip(depths, forced):
        for p in ds["data"]:
            assert p["spec_k"] == k and not p["spec_auto"]
            if p["users"] not in drafts or p["total_tps"] > drafts[p["users"]]["total_tps"]:
                drafts[p["users"]] = p
    assert len(auto["data"]) == len(off["data"])
    for point, base in zip(auto["data"], off["data"]):
        users = point["users"]
        assert users == base["users"] == point["spec_probe_concurrency"]
        draft = drafts.get(users)
        use_draft = draft is not None and draft["total_tps"] >= 1.01 * base["total_tps"]
        expected = draft if use_draft else base
        assert point["spec_k"] == expected["spec_k"]
        assert point["spec_beneficial"] == use_draft
        for key in ("total_tps", "y", "lat"):
            assert point[key] == expected[key]
    by_users = {p["users"]: p for p in auto["data"]}
    if calibrated:
        assert [by_users[n]["spec_k"] for n in (1, 8, 32, 128, 512)] == [3, 0, 4, 4, 3]
        assert by_users[128]["spec_alpha_source"] == "measured prefix survival"
    else:
        assert by_users[1]["spec_k"] == by_users[128]["spec_k"] == 5
        assert by_users[128]["spec_alpha_source"] == "unmeasured profile prior"
        assert by_users[32]["spec_k"] == 0
        assert by_users[32]["spec_candidate_k"] == 5
        assert by_users[32]["spec_candidate_speedup"] < 1
    assert max(by_users) > max(drafts)
    assert by_users[max(by_users)]["spec_candidate_k"] == 0


@pytest.mark.parametrize("k,tau", [(3, 2.283), (4, 2.4565), (5, 2.536)])
def test_1214_uses_depth_specific_prefix_measurements_unless_overridden(k, tau):
    model = MODELS["deepseek-v4.1-flash-1214"]
    measured = resolve_spec_runtime(model, "dspark", k, 0, "mxfp4")
    assert measured.profile.measured_at(k)
    assert measured.profile.evidence_url.endswith("deepseek-v4-1-flash-1214-a100/")
    assert measured.proposed_tokens == measured.k == k
    assert measured.tau == pytest.approx(tau)
    assert sum(measured.alpha**j for j in range(k + 1)) == pytest.approx(tau)
    override = resolve_spec_runtime(model, "dspark", k, 0.5, "mxfp4")
    assert override.prefix_survival == tuple(0.5**j for j in range(1, k + 1))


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
    shared = 2 * s.profile.shared_output_params
    assert s.weight_reads(m, 4096) == pytest.approx(s.additional_weight_bytes + shared)
    assert s.weight_reads(m, 8, prefill=True) == pytest.approx(s.weight_reads(m, 8) - shared)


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


def test_published_depths_and_mixed_window_costs_are_specific_to_the_target():
    m = MODELS["q9"]
    native = resolve_spec_runtime(m, "mtp", 7, 0, "bf16")
    draft = resolve_spec_runtime(m, "dflash", 7, 0, "bf16")
    assert native.passes == 7 and draft.passes == 1
    assert native.tau == pytest.approx(4.551)
    assert draft.tau == pytest.approx(4.606)
    assert native.profile.measured_at(7) and not native.profile.measured_at(1)
    assert native.additional_weight_bytes == 486_581_248
    assert native.draft_weight_bytes == 486_581_248 + 2 * 4096 * 248_320
    assert draft.additional_weight_bytes == 2_583_809_024
    row = 2 * 8 * 128 * 2
    for read in (False, True):
        assert draft_cache_bytes(draft, 8192, 1, 1, 0, read=read) == (5 * 4096 + 8192) * row
        assert draft_cache_bytes(draft, 8192, 2, 4, 0, read=read) == (2 * 4096 + 8192) * row / 4
    override = resolve_spec_runtime(m, "dflash", 7, 0.5, "bf16")
    assert override.tau == pytest.approx(sum(0.5**j for j in range(8)))


def test_shared_kv_and_copied_embedding_have_opposite_storage_and_traffic_costs():
    for key, method in [("g31", "mtp"), ("hy4-flash", "dfly2")]:
        m = MODELS[key]
        spec = resolve_spec_runtime(m, method, 0, 0, m.native_precision_key)
        assert spec.additional_weight_bytes > 0
        assert draft_cache_bytes(spec, 8192, 1, 1, 1e9) == 0
        assert draft_cache_bytes(spec, 8192, 1, 1, 1e9, read=True) > 0
    m = MODELS["l8"]
    eagle = resolve_spec_runtime(m, "eagle3", 3, 0, "bf16")
    assert eagle.additional_weight_bytes == 1_900_436_736
    assert eagle.weight_reads(m, 3) == 1_900_436_736 - (128_256 - 3) * 4096 * 2


def test_native_modules_follow_checkpoint_packaging_and_topology():
    m = MODELS["qwen38-27b"]
    bundled = resolve_spec_runtime(m, "mtp", 7, 0, "bf16")
    assert bundled.additional_weight_bytes == 0 < bundled.draft_weight_bytes
    m = MODELS["mimo-v2.6-flash-rl"]
    staged = resolve_spec_runtime(m, "mtp", 3, 0, "mxfp4")
    assert staged.additional_weight_bytes == 0 and staged.passes == 3
    assert staged.weight_reads(m, 1) == 1_189_400_448 / 3 + 2 * 152_576 * 4096
    assert resolve_spec_runtime(m, "mtp", 3, 0, "bf16").additional_weight_bytes > 0
    assert resolve_spec_runtime(m, "dflash", 7, 0, "mxfp4").additional_weight_bytes == 2_936_114_304
    m = MODELS["deepseek-v4.1-flash"]
    dspark = resolve_spec_runtime(m, "dspark", 5, 0, "mxfp4")
    assert dspark.additional_weight_bytes == 0
    assert dspark.inactive_expert_bytes == 7_219_445_760 * 125 / 128
    assert dspark.weight_reads(m, 2) - dspark.weight_reads(m, 1) == pytest.approx(
        dspark.inactive_expert_bytes * 3 / 128 + 2 * 256
    )


def test_draft_comparison_ranks_feasible_options_without_changing_the_assignment():
    from presentation.cards.drafts import draft_comparison
    from presentation.model_cards import get_model_info

    am = ModelAssignment(2, "q9", 1, 1, 1, 1, "bf16", spec_method="dflash", spec_k=7)
    state = PlannerState(gpus=[GpuPool(1, "H100", 1)], models=[am])
    for alpha in (0, 0.12):
        state.spec_acceptance = alpha
        before = serialize_scenario(state, None)
        choices = draft_comparison(state, am, get_model_info(state, am))["choices"]
        assert serialize_scenario(state, None) == before
        assert [c["profile"].method for c in choices] == ["mtp", "dflash"]
        assert choices[0]["probe"].speedup > choices[1]["probe"].speedup
        assert all(c["probe"].beneficial == (alpha == 0) for c in choices)
        assert all(c["basis"] == ("override" if alpha else "published fit") for c in choices)


def test_catalog_exposes_only_reviewed_target_choices_and_keeps_saved_lookup_removable():
    import re

    from data.draft_catalog import DRAFT_REVIEW_DATE

    client = create_test_app(REQUEST_RATE_LIMIT=100_000).test_client()
    catalog = {m["key"]: m for m in client.get("/api/v1/catalog").get_json()["models"]}
    for m in catalog.values():
        for p in m["spec_methods"]:
            assert m["kind"] == "llm" and p["id"] != "ngram"
            assert p["reviewed_at"] == DRAFT_REVIEW_DATE
            assert p["source"].startswith("https://")
            if p["downloads_30d"] is not None:
                assert p["downloads_30d"] >= 0
                assert re.search(r"/(tree|blob)/[a-f0-9]{40}", p["source"])
    q9 = {p["id"]: p for p in catalog["q9"]["spec_methods"]}
    assert q9["mtp"]["downloads_30d"] is None
    assert q9["dflash"]["downloads_30d"] == 47_434
    assert q9["mtp"]["published_fit_ks"] == q9["dflash"]["published_fit_ks"] == [3, 7, 15]
    assert {p["id"] for p in catalog["minimax3"]["spec_methods"]} == {"eagle3", "dspark"}
    assert not catalog["granite42-3b"]["spec_methods"]
    assert "Granite" in catalog["granite42-3b"]["spec_unavailable_reason"]
    am = ModelAssignment(2, "granite42-3b", 1, 1, 1, 1, "bf16", spec_method="ngram", spec_k=4)
    payload = serialize_scenario(PlannerState(gpus=[GpuPool(1, "H100", 1)], models=[am]), None)
    result = client.post("/scenario/import", data={"json": json.dumps(payload)})
    assert 'value="ngram" selected' in result.text and "saved scenario" in result.text
    row = client.get("/scenario/export").get_json()["panel_a"]["models"][0]
    assert (row["spec_method"], row["spec_k"]) == ("ngram", 4)
    result = client.post(
        "/model/spec", data={"panel": "A", "uid": row["uid"], "method": "off", "spec_k": 0}
    )
    assert 'value="ngram"' not in result.text and "Off only" in result.text
