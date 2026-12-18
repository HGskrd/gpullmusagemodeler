"""Cross-family invariants for the December 18 audit."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from data import GPUS, MODELS
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _prefill_attention_work, context_supported
from engine.inference.decode import _decode_step_time
from engine.inference.overheads import _active_weight_bytes, effective_prefill_length
from engine.inference.prefill import compute_prefill
from engine.inference.speculation import resolve_spec_runtime
from engine.placement.eligibility import model_serves_project
from engine.placement.formats import auto_configured_model


@pytest.mark.parametrize("key", ["l8", "g31", "q35", "mistral-5-nano"])
def test_warm_attention_charges_only_new_queries_over_all_keys(key):
    m = MODELS[key]

    def work(n):
        return _prefill_attention_work(m, 2, n, 1)

    warm = _prefill_attention_work(m, 2, 8192, 1, cached_tokens=57_344)
    assert warm == pytest.approx(work(65_536) - work(57_344))
    assert warm > work(8192)


@pytest.mark.parametrize(
    "key", ["deepseek-v4-flash", "deepseek-v4.1-flash", "kimi-k3.1-pro", "qwen4-35b-a3b"]
)
def test_sparse_suffix_scans_the_original_context(key):
    m = MODELS[key]
    cold = _prefill_attention_work(m, 1, 128, 1)
    warm = _prefill_attention_work(m, 1, 128, 1, cached_tokens=65_408)
    assert cold < warm < _prefill_attention_work(m, 1, 65_536, 1)
    assert _prefill_attention_work(m, 1, 0, 1, cached_tokens=65_536) == 0


def test_full_hit_recomputes_logits_and_checks_capacity():
    m = MODELS["l8"]
    assert effective_prefill_length(0, 1) == 0
    assert effective_prefill_length(65536, 1) == 1

    def prefill(n, batch):
        return compute_prefill(
            m,
            1,
            1,
            batch,
            1,
            n,
            GPUS["H100"],
            0.9,
            4,
            "bf16",
            EfficiencyParams(),
            kv_residency_seq_len=65536,
        )

    single = prefill(0, 1)
    assert single and single == prefill(1, 1)
    assert single.service_time > 0
    assert prefill(0, single.max_batch + 1) is None


def test_prompt_limit_and_output_reservation_are_distinct():
    m = MODELS["nemotron35-bolt-e2b"]
    assert context_supported(m, 65536, 65536)
    assert not context_supported(m, 65537, 1)
    assert not context_supported(m, 1, 65537)
    assert "ctx_128k" not in m.capabilities
    args = (m, 1, 1, 1, 1, 65536, GPUS["B300"], 0.9, 2, "bf16", EfficiencyParams())
    base = compute_prefill(*args)
    reserved = compute_prefill(*args, reserve_output_tokens=65536)
    assert base and reserved
    assert base.service_time == reserved.service_time
    assert base.max_batch > reserved.max_batch


def test_expert_traffic_matches_exhaustive_two_token_routes():
    # 4 expert matrices at 2 GB each plus 2 GB shared, top-1.
    m = replace(
        MODELS["q35"],
        key="toy-four",
        native_runtime_weight_bytes=0,
        total_params=5e9,
        active_params=2e9,
        active_weight_params=0,
        moe_routed_experts=4,
        moe_active_experts=1,
        bf16_weight_bytes_per_param=2,
    )
    mean = sum(2e9 * (1 + len({a, b})) for a in range(4) for b in range(4)) / 16
    assert _active_weight_bytes(m, "bf16", positions=2) == pytest.approx(mean)
    assert _active_weight_bytes(m, "bf16", positions=1000) == pytest.approx(10e9)


def test_all_non_hybrid_expert_reads_respect_resident_bytes_and_reuse():
    for k, m in MODELS.items():
        if (
            not m.is_moe
            or m.hybrid_moe
            or m.is_asr_model
            or m.is_decision_model
            or m.is_embedding_model
        ):
            continue
        if k != "nemotron35-bolt-74b":
            assert 0 < m.moe_active_experts < m.moe_routed_experts, k
        prec = m.native_precision_key
        m = auto_configured_model(m, prec)
        reads = [_active_weight_bytes(m, prec, positions=n) for n in (1, 8, 128, 16384)]
        assert reads == sorted(reads) and reads[0] < reads[1], k
        assert reads[-1] <= m.gpu_weight_bytes(prec) * m.parameter_passes + 1, k


def test_decode_expert_union_uses_microbatch_times_verification_width():
    m = MODELS["q35"]
    spec = resolve_spec_runtime(m, "ngram", 3, 0, "bf16")
    with patch("engine.inference.decode._active_weight_bytes", wraps=_active_weight_bytes) as reads:
        _decode_step_time(m, 1, 4, 9, GPUS["B300"], "bf16", 1024, EfficiencyParams(), spec=spec)
    assert reads.call_args.kwargs["positions"] == 3 * (
        spec.k + spec.profile.verify_anchor_positions
    )


def test_image_input_routing_preserves_quality_and_workload_gates():
    p = SimpleNamespace(
        workload_kind="llm", requires=frozenset({"images"}), difficulty=0, min_success_rate=0
    )
    for k in ("q08", "q2", "q4", "q9", "q35", "ms32", "n3", "n8", "n14", "dv24"):
        assert model_serves_project(MODELS[k], p), k
    assert not model_serves_project(MODELS["l8"], p)
    p.quality_floor = 1.1
    assert not model_serves_project(MODELS["q35"], p)


def test_cached_prefix_reads_are_charged_once_per_replica_and_sequence():
    m = MODELS["l8"]
    g = GPUS["H100"]
    eff = EfficiencyParams(overhead=0, paged_oh=0)
    # Llama 3.1 8B, 32 layers and eight 128-wide KV heads, TP2.
    for dp in (1, 2):
        hit = compute_prefill(
            m, 2, 1, 2 * dp, dp, 0, g, 0.90, 4, "bf16", eff, kv_residency_seq_len=65536
        )
        cold = compute_prefill(m, 2, 1, 2 * dp, dp, 1, g, 0.90, 4, "bf16", eff)
        assert hit and cold
        additional_read = 2 * 65535 * 32 * 4 * 128 * 2 * 2
        assert hit.service_time - cold.service_time == pytest.approx(
            additional_read / (g.effective_bw * eff.bw_eff)
        )


def test_warm_pipeline_cannot_avoid_reading_one_full_set_of_weights():
    m = MODELS["l8"]
    g = GPUS["B300"]
    eff = EfficiencyParams(overhead=0, paged_oh=0)
    # The first microbatch must cross the whole pipeline once. Additional
    # batches pay the slowest stage. Eight equal stages read eight sets total.
    interval = m.active_weight_bytes("bf16") / (8 * g.effective_bw * eff.bw_eff)
    for bs in (1, 7, 8, 9):
        r = compute_prefill(m, 1, 8, bs, 1, 1, g, 0.9, 4, "bf16", eff, kv_residency_seq_len=64)
        assert r and r.service_time >= (7 + min(8, bs)) * interval


def test_disjoint_expert_ceiling_excludes_inactive_towers():
    m = auto_configured_model(MODELS["deepseek-v4.1-flash"], "bf16")
    one = _active_weight_bytes(m, "bf16", "prefill")
    two = _active_weight_bytes(m, "bf16", "prefill", positions=2)
    assert one < two <= 2 * one


@pytest.mark.parametrize("key", ["mm31", "cohere-embed-v4-0"])
def test_unpublished_local_proxies_are_manual_only(key):
    from data.artifacts import artifact_options
    from domain.configuration import PlannerState
    from domain.hardware import add_gpu
    from engine.placement.addition import plan_model_add
    from presentation.reports import format_projection_report

    state = PlannerState()
    add_gpu(state, "B300", 1)
    model = MODELS[key]
    from engine.market.shortlist import _swap_candidate_shortlist

    current, kind = (
        ("qwen3-embedding-8b", "embedding") if model.is_embedding_model else ("g12", "llm")
    )
    candidates = _swap_candidate_shortlist(MODELS[current], state, kind, len(MODELS))
    assert candidates and key not in {k for k, _, _ in candidates}
    assert model.local_capacity_proxy
    assert "Hypothetical" in artifact_options(model)[0]["label"]
    assert plan_model_add(state, model, automatic=True) is None
    plan = plan_model_add(state, model)
    assert plan is not None
    plan.apply(state)
    assert "hypothetical" in format_projection_report(state, None)


def test_short_steps_keep_submillisecond_precision():
    from engine.inference.decode import _compute_decode_core
    from engine.inference.speech import compute_realtime_capacity

    gpu = GPUS["B300"]
    eff = EfficiencyParams()
    result = _compute_decode_core(MODELS["l8"], 1, 1, 1, 1, gpu, 0.9, 2, "bf16", 1024, 128, eff)
    assert result and result.step_ms * result.per_user_tps == pytest.approx(1000)
    speech = compute_realtime_capacity(
        MODELS["granite-speech-5.0-470m-turboctc"], (1, 1, 1), 1, gpu, 0.9, 2, "bf16", eff
    )
    assert speech and speech.step_ms > 0


@pytest.mark.parametrize(
    "key", ["qwen38-flash-next", "qwen4-35b-a3b", "glm53f", "hy4-flash", "minimax3"]
)
def test_grouped_sparse_prefill_equals_sum_of_per_query_gathers(key):
    from engine.inference.attention import _gather_pairs
    from engine.inference.geometry import sparse_gather_rows

    model = MODELS[key]
    total = 0
    for i in range(1, 4101):
        total += sparse_gather_rows(model, i)
        assert _gather_pairs(model, i) == total


def test_minimax_full_layers_pay_dense_attention_above_top_k():
    from engine.inference.attention import _decode_attention_work, _sparse_indexer_work

    m = MODELS["minimax3"]
    n = 8192
    dot = _decode_attention_work(m, 1, n, 1) - _sparse_indexer_work(m, 1, n, prefill=False)
    assert dot == 4 * m.attention_query_head_count * m.head_dim * (3 * n + 57 * 2048)


def test_native_workloads_do_not_report_text_generation_capacity():
    from engine.inference.decode import _compute_decode_core
    from engine.inference.processing import compute_data

    device = GPUS["B300"], 0.9, 2, "bf16"
    eff = EfficiencyParams()
    for model in MODELS.values():
        if not (model.is_embedding_model or model.is_asr_model or model.is_decision_model):
            continue
        assert _compute_decode_core(model, 1, 1, 1, 1, *device, 512, 128, eff) is None
        assert compute_prefill(model, 1, 1, 1, 1, 512, *device, eff) is None
        assert compute_data(model, (1, 1, 1), (1, 1, 1), 1, 512, 128, *device, 0, eff, eff) is None


def test_slow_generative_request_keeps_a_positive_rate():
    from engine.inference.processing import compute_data

    eff = EfficiencyParams()
    r = compute_data(
        MODELS["g31"],
        (1, 1, 1),
        (1, 1, 1),
        1,
        32768,
        8192,
        GPUS["H100"],
        0.9,
        4,
        "bf16",
        0,
        eff,
        eff,
    )
    assert 0 < r.rps < 0.005 and r.tps == round(40960 * r.rps)


@pytest.mark.parametrize("key", ["qwen4-35b-a3b", "kimi-k3.1-pro", "deepseek-v4-pro", "minimax3"])
def test_replicated_indexer_compute_is_not_divided_by_tensor_width(key):
    from engine.inference.attention import _decode_attention_work, _sparse_indexer_work

    m = MODELS[key]
    n = 8192
    for prefill, fn in [(True, _prefill_attention_work), (False, _decode_attention_work)]:
        scan = _sparse_indexer_work(m, 1, n, prefill=prefill)
        shards = 4 if key == "minimax3" else 1
        assert fn(m, 1, n, 1, tp=8) == pytest.approx(fn(m, 1, n, 1) + scan * (8 / shards - 1))


def test_vllm_speculative_state_includes_history_and_rollback_but_not_extra_base_reads():
    from engine.inference.geometry import (
        per_replica_kv_cache_bytes,
        per_replica_recurrent_state_bytes,
    )

    m = replace(MODELS["qwen38-27b"], serving_runtime="vllm", recurrent_precision="auto")
    state = per_replica_recurrent_state_bytes(m, "bf16", 1, 1)
    k = 15
    with_draft = per_replica_kv_cache_bytes(m, 8192, "bf16", 1, 1, spec_tokens=k)
    no_draft = per_replica_kv_cache_bytes(m, 8192, "bf16", 1, 1)
    conv_per_slot = (
        m.linear_attention_layer_count
        * (
            m.linear_attention_head_count * m.linear_attention_head_size
            + 2 * m.linear_attention_k_head_count * m.linear_attention_k_head_size
        )
        * 2
    )
    assert with_draft - no_draft == k * state + (1 + k) * k * conv_per_slot
    assert per_replica_recurrent_state_bytes(m, "bf16", 1, 1) == state


def test_mistral_large4_shared_sources_require_one_pipeline_stage_in_vllm():
    from engine.inference.memory import compute_memory
    from engine.inference.strategies import valid_strategies

    m = replace(MODELS["mistral-large-4"], serving_runtime="vllm")
    assert compute_memory(m, 4, 2, GPUS["B300"], 0.9, 4, "fp8", EfficiencyParams()) is None
    layouts = valid_strategies(m, 8, GPUS["B300"], 0.9, 4, "fp8")
    assert layouts and all(pp == 1 for _, pp, _ in layouts)
