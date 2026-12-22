"""Numerical invariants for the Mistral 5 preview serving architecture."""

from dataclasses import replace
from unittest.mock import patch

import pytest

from data import GPUS, MODELS
from data.artifacts import configured_model, default_artifact_id
from domain.configuration import PlannerState
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _sparse_indexer_work
from engine.inference.communication import communication_breakdown
from engine.inference.decode import _decode_step_time
from engine.inference.execution import resolve_execution
from engine.inference.geometry import prefill_parameter_tokens
from engine.inference.hybrid import draft_seconds, expected_experts, residual_work, weight_reads
from engine.inference.memory import (
    compute_memory,
    gdp_state_bytes,
    hybrid_stage_cache_bytes,
    hybrid_stage_weights,
    sequence_capacity,
)
from engine.inference.parallelism import tp_supported
from engine.inference.prefill import compute_prefill
from engine.inference.speculation import resolve_spec_runtime
from engine.inference.strategies import valid_strategies
from scenarios import deserialize_scenario, serialize_scenario

PREC = "mxfp4"


@pytest.fixture(params=["mistral-5-nano", "mistral-5-flash"])
def model(request):
    m = MODELS[request.param]
    return configured_model(m.key, default_artifact_id(m, PREC), "auto", "auto", "auto")


def test_routed_reads_count_unique_experts_per_forward(model):
    topology = model.hybrid_moe
    trunk = topology.stages(1)[0]
    assert expected_experts(512, 10, 0) == 0
    assert expected_experts(512, 10, 1) == 10
    assert expected_experts(512, 10, 4) == pytest.approx(38.84330928)
    assert expected_experts(512, 10, 32) == pytest.approx(239.63571485)
    assert expected_experts(512, 10, 8192) == 512
    row = model.hidden_size * 2
    single = weight_reads(model, trunk, PREC, 1, 1)
    assert single == pytest.approx(model.active_weight_bytes(PREC) + row)
    expert = 2 * model.moe_latent_dim * model.moe_intermediate_dim * 17 / 32
    # Two independent top-10 sets intersect in 100/512 experts on average.
    assert weight_reads(model, trunk, PREC, 1, 2) - single == pytest.approx(
        topology.routed_layers * (10 - 100 / 512) * expert + row
    )
    spec = resolve_spec_runtime(model, "mtp", 3, 0, PREC)
    assert weight_reads(model, topology.draft, PREC, 1, 1, draft=True) == spec.draft_weight_bytes


def test_gdp_rollback_residency_and_verification_traffic(model):
    spec = resolve_spec_runtime(model, "mtp", 3, 0, PREC)
    g = GPUS["B200"]
    eff = EfficiencyParams()
    seq = 4096
    heads = model.linear_attention_head_count // 2 * model.linear_attention_layer_count
    matrix = heads * 128 * 64 * 4
    history = heads * (128 + 3 * (128 + 64)) * 6 * 2
    assert gdp_state_bytes(model, PREC, 2, 3) == (matrix, history)
    attention = (model.kv_layer_count + 1) * (528 + 132)
    assert hybrid_stage_cache_bytes(model, seq, PREC, 1, 2, spec) == (
        4 * (matrix + history) + seq * attention,
    )
    assert compute_memory(model, 2, 1, g, 0.9, 4, PREC, eff, spec).kv_per_token == attention
    with (
        patch("engine.inference.decode.target_seconds", return_value=0) as target,
        patch("engine.inference.decode.draft_seconds", wraps=draft_seconds) as draft,
    ):
        _decode_step_time(model, 2, 1, 3, g, PREC, seq, eff, spec=spec)
    # Three users verify four positions each. Only one initial matrix read,
    # four checkpoint writes and one extended history update per sequence.
    assert target.call_args.args[5:7] == (12, 12)
    reads = model.kv_layer_count * (2048 * 528 + seq * 132)
    assert target.call_args.args[-1] == 3 * (5 * matrix + 2 * history + 4 * reads)
    assert [call.args[-1] for call in draft.call_args_list] == [4, 1]


def test_prompt_charges_one_head_and_seeds_the_optional_drafter(model):
    spec = resolve_spec_runtime(model, "mtp", 3, 0, PREC)
    g = GPUS["B200"]
    eff = EfficiencyParams(overhead=0, paged_oh=0, moe_imbalance=1)
    seq = 8192
    head = 262_144 * model.hidden_size
    assert prefill_parameter_tokens(model, seq) == seq * model.prefill_active_params + head
    assert prefill_parameter_tokens(model, 0) == 0
    assert _sparse_indexer_work(model, 1, seq, prefill=True) == (
        seq * (seq + 1) * model.sparse_indexer_heads * 128 * model.sparse_indexer_layers
    )

    def run(missing, runtime):
        return compute_prefill(model, 2, 1, 1, 1, missing, g, 0.9, 4, PREC, eff, runtime, seq)

    baseline, full, suffix, hit = run(seq, None), run(seq, spec), run(1024, spec), run(0, spec)
    assert full.service_time - baseline.service_time == pytest.approx(
        draft_seconds(model, g, PREC, 2, eff, spec, 1, seq, seq, prefill=True)
    )
    assert (
        0 < hit.service_time == run(1, spec).service_time < suffix.service_time < full.service_time
    )
    assert hit.max_batch == suffix.max_batch == full.max_batch < baseline.max_batch
    assert (
        suffix.service_time
        > compute_prefill(model, 2, 1, 1, 1, 1024, g, 0.9, 4, PREC, eff, spec).service_time
    )


def test_tensor_and_pipeline_placement(model):
    spec = resolve_spec_runtime(model, "mtp", 3, 0, PREC)
    g = GPUS["B200"]
    eff = EfficiencyParams()
    assert tp_supported(model, 8)
    assert not tp_supported(model, 16)
    assert all(tp <= 8 for tp, _, _ in valid_strategies(model, 16, g, 0.9, 4, PREC, spec))
    assert compute_memory(model, 16, 1, g, 0.9, 4, PREC, eff) is None
    assert compute_memory(model, 1, model.hybrid_moe.blocks + 1, g, 0.9, 4, PREC, eff) is None
    # The checkpoint's replicated TP matrices stay whole on both ranks.
    nano = model.key.endswith("nano")
    rank = 31_129_131_966 if nano else 129_998_983_638
    assert hybrid_stage_weights(model, 2, 1, PREC, spec) == (rank,)
    before = hybrid_stage_weights(model, 2, 3, PREC, None)
    weights = hybrid_stage_weights(model, 2, 3, PREC, spec)
    assert sum(weights) == rank
    assert before[:-1] == weights[:-1] and before[-1] < weights[-1]
    caches = hybrid_stage_cache_bytes(model, 8192, PREC, 3, 2, spec)
    assert sum(caches) == hybrid_stage_cache_bytes(model, 8192, PREC, 1, 2, spec)[0]
    mem = compute_memory(model, 2, 3, g, 0.9, 4, PREC, eff, spec)
    assert mem.weights == max(weights)
    slots = sequence_capacity(model, 8192, PREC, 3, 2, spec, mem, eff)
    limits = [(g.mem * 0.9 - mem.profiled_non_kv - w) * 0.98 / c for w, c in zip(weights, caches)]
    assert slots <= min(limits) < slots + 1


def test_residuals_and_opt_in_shortcut_overlap(model):
    g = GPUS["B200"]
    eff = EfficiencyParams()
    assert eff.shortcut_overlap == 0
    tokens = 32
    elems = tokens * model.hidden_size * 3
    traffic, work = residual_work(model, tokens)
    assert traffic == 2 * elems * (2 * model.layers + model.hybrid_moe.routed_layers)
    assert work > 0
    serial = communication_breakdown(model, 2, 2, tokens, 1024, g, eff)
    overlap = communication_breakdown(
        model, 2, 2, tokens, 1024, g, replace(eff, shortcut_overlap=0.5)
    )
    assert serial.pp_boundary == pytest.approx(
        3e-6 + 2 * elems / (g.scale_up_collective_bw * eff.link_eff)
    )
    assert serial.dense_tp > overlap.dense_tp > 0
    assert serial.pp_boundary == overlap.pp_boundary
    restored, _ = deserialize_scenario(serialize_scenario(PlannerState(shortcut_overlap=0.5), None))
    assert (
        restored.prefill_efficiency.shortcut_overlap
        == restored.decode_efficiency.shortcut_overlap
        == 0.5
    )


def test_spark_requires_patched_execution(model):
    g = GPUS["DGX_SPARK"]
    execution = resolve_execution(g, model, PREC)
    assert execution.path == "w4a16" and "patched" in execution.note
    assert (
        resolve_execution(g, replace(model, execution_backend="native"), PREC).status
        == "unsupported"
    )
    assert resolve_execution(GPUS["B200"], model, PREC).path == "native"


def test_auto_retains_target_only_when_drafter_does_not_fit():
    from domain.hardware import add_gpu
    from engine.inference.runtime import spec_runtime_for
    from planner_service import add_model, set_model_spec
    from presentation.model_cards import get_model_info

    state = PlannerState()
    add_gpu(state, "DGX_SPARK", 1)
    add_model(state, "mistral-5-nano")
    am = state.models[0]
    state.mu = 0.51  # 61.28 GB for weights + cache after the runtime reserve
    baseline = get_model_info(state, am)
    assert baseline["decode_max_slots"] > 0
    set_model_spec(state, am.uid, "mtp", 0)
    assert (am.spec_method, am.spec_k) == ("mtp", 0)
    assert spec_runtime_for(state, am, am.model) is None
    limited = get_model_info(state, am)
    assert not limited["spec"]["active"]
    assert limited["decode_mem"] == baseline["decode_mem"]
    state.mu = 0.90
    assert spec_runtime_for(state, am, am.model).k == 3
