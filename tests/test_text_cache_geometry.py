"""Regression cases for the 2026-12-18 text geometry and sharding audit."""

from dataclasses import replace

import pytest

from data import MODELS
from data.text_geometry import LAYER_PATTERNS
from engine.inference.geometry import (
    _attention_row_flops_per_head,
    _kv_bytes_per_layer,
    _kv_projection_count,
    attention_kv_read_bytes_for_sequence,
    kv_cache_bytes_for_sequence,
    linear_attention_state_bytes,
    per_replica_kv_cache_bytes,
    per_replica_recurrent_state_bytes,
    per_replica_token_kv_cache_bytes,
    per_replica_token_kv_read_bytes,
    sparse_index_rows,
)
from engine.inference.parallelism import kv_duplication_groups, kv_shards, tp_supported
from engine.placement.formats import auto_configured_model


@pytest.mark.parametrize("key,pattern", LAYER_PATTERNS.items())
def test_schedule_matches_catalog_and_all_layers_are_accounted_for(key, pattern):
    m = MODELS[key]
    assert set(pattern) <= set("FWISRCME")
    assert len(pattern) == m.layers
    assert sum(pattern.count(kind) for kind in "FWIS") == m.attention_layer_count
    assert pattern.count("W") == m.local_attention_layers
    assert pattern.count("I") == m.sparse_indexer_layers
    assert pattern.count("R") + pattern.count("M") == m.linear_attention_layer_count
    assert ("C" in pattern) == bool(m.short_conv_state_elements)


@pytest.mark.parametrize(
    "key,expected",
    [("g12", 2_483_027_968), ("g26", 2_894_069_760), ("g31", 11_576_279_040)],
)
def test_gemma_shares_projection_weights_but_holds_both_normalized_buffers(key, expected):
    m = MODELS[key]
    assert _kv_projection_count(m, True) == 1
    assert _kv_projection_count(m, False) == 2
    assert kv_cache_bytes_for_sequence(m, 131072, "bf16") == expected
    assert attention_kv_read_bytes_for_sequence(m, 131072, "bf16") == expected
    fp8 = replace(m, cache_precision="fp8")
    assert kv_cache_bytes_for_sequence(fp8, 131072, "bf16") == expected / 2


def test_bolt_uses_three_global_producers_but_seven_attention_consumers():
    m = MODELS["nemotron35-bolt-e2b"]
    global_bytes = 131072 * 512 * 2 * 2
    window_bytes = 512 * 256 * 2 * 2
    assert kv_cache_bytes_for_sequence(m, 131072, "bf16") == 3 * global_bytes + 12 * window_bytes
    assert attention_kv_read_bytes_for_sequence(m, 131072, "bf16") == (
        7 * global_bytes + 28 * window_bytes
    )
    assert _attention_row_flops_per_head(m) == 4 * 512


@pytest.mark.parametrize("key,heads", [("mimo-v2.5", 4), ("mimo-v2.5-pro", 8)])
def test_mimo_splits_unequal_key_and_value_widths_before_sharding(key, heads):
    m = MODELS[key]
    assert m.attention_value_head_size == 128
    assert _attention_row_flops_per_head(m) == 2 * (192 + 128)
    full = m.layers - m.local_attention_layers
    local_rows = 128 * m.local_attention_layers
    row = (192 + 128) * 2
    assert (
        kv_cache_bytes_for_sequence(m, 131072, "bf16")
        == (full * 131072 * heads + local_rows * 8) * row
    )
    assert (
        per_replica_token_kv_cache_bytes(m, 131072, "bf16", 1, 8)
        == (full * 131072 + local_rows) * row
    )


@pytest.mark.parametrize(
    "key",
    [
        "glm47f",
        "glm53",
        "glm53f",
        "hy4",
        "hy4-preview",
        "hy4-flash",
        "kimi-k3",
        "kimi-k3.1-pro",
        "kimi-linear-48b",
        "ling32-air",
        "ling32-flash",
        "ml3",
        "ms4",
    ],
)
def test_absorbed_mla_replicates_both_latent_and_index(key):
    m = MODELS[key]
    tp = 4 if key == "glm47f" else 8
    assert tp_supported(m, tp)
    assert kv_shards(m, tp) == 1
    assert kv_duplication_groups(m, tp) == tp
    seq = 65536
    resident = kv_cache_bytes_for_sequence(m, seq, "bf16")
    reads = attention_kv_read_bytes_for_sequence(m, seq, "bf16")
    assert per_replica_token_kv_cache_bytes(m, seq, "bf16", 1, tp) == resident
    assert per_replica_token_kv_read_bytes(m, seq, "bf16", 1, tp) == reads
    if m.sparse_attention_top_k:
        assert 0 < reads < resident


def test_kimi_prefill_projection_width_does_not_change_absorbed_decode():
    m = MODELS["kimi-linear-48b"]
    assert (m.head_dim, m.attention_value_head_size, m.hidden_size) == (192, 128, 2304)
    assert _attention_row_flops_per_head(m) == 2 * (576 + 512)
    assert _kv_bytes_per_layer(m, "bf16") == 576 * 2


def test_replication_does_not_enable_an_unsupported_mla_runtime():
    m = MODELS["ling31-flash-560b-a25b"]
    assert tp_supported(m, 1)
    assert not tp_supported(m, 8)


@pytest.mark.parametrize("key", ["deepseek-v4-pro", "deepseek-v4-flash"])
def test_deepseek_inline_rope_and_packed_layout_are_distinct(key):
    m = MODELS[key]
    assert _attention_row_flops_per_head(m) == 2048
    assert _kv_bytes_per_layer(replace(m, cache_precision="bf16"), "bf16") == 512 * 2
    assert _kv_bytes_per_layer(replace(m, cache_precision="fp8"), "bf16") == 448 + 128 + 8


@pytest.mark.parametrize(
    "key,main_layers,index_layers,index_bytes",
    [("glm53", 78, 21, 132), ("hy4-preview", 78, 21, 132), ("kimi-k3.1-pro", 24, 24, 132)],
)
def test_sparse_consumers_gather_topk_and_only_index_owners_scan(
    key, main_layers, index_layers, index_bytes
):
    m = replace(MODELS[key], cache_precision="fp8")
    index = index_layers * 131072 * index_bytes
    assert per_replica_token_kv_cache_bytes(m, 131072, "bf16", 1, 8) == (
        main_layers * 131072 * 576 + index
    )
    assert per_replica_token_kv_read_bytes(m, 131072, "bf16", 1, 8) == (
        main_layers * 2048 * 576 + index
    )


@pytest.mark.parametrize(
    "key,layers,main,index,tail",
    [
        ("glm53f", 11, 512, 132, 2 * 128 * 2),
        ("qwen38-flash-next", 12, 2 * 256, 256, 128 * 2 + 24),
        ("qwen4-35b-a3b", 10, 2 * 256, 256, 128 * 2 + 24),
    ],
)
@pytest.mark.parametrize("seq", [1, 3, 4, 2048, 4099, 131072])
def test_one_key_per_completed_group_and_separate_raw_ring(key, layers, main, index, tail, seq):
    m = replace(MODELS[key], cache_precision="fp8", recurrent_precision="fp32")
    tp = 8
    assert sparse_index_rows(m, seq) == seq // 4
    pool = (seq // 4) * index
    resident = layers * (seq * main + pool)
    reads = layers * (min(seq, 2048 + seq % 4) * main + pool)
    assert per_replica_token_kv_cache_bytes(m, seq, "bf16", 1, tp) == resident
    assert per_replica_token_kv_read_bytes(m, seq, "bf16", 1, tp) == reads
    state = per_replica_recurrent_state_bytes(m, "bf16", 1, tp)
    for k, slots in [(0, 4), (1, 8), (5, 16), (0, 4)]:
        assert per_replica_kv_cache_bytes(m, seq, "bf16", 1, tp, spec_tokens=k) == (
            resident + state + layers * slots * tail
        )


def test_hy4_flash_reserves_current_group_inside_topk_and_replicates_fp32_ring():
    m = replace(MODELS["hy4-flash"], cache_precision="bf16")
    seq = 4096
    row = 576 * 2
    window = 30 * 512 * row
    # The last group is complete in storage but is the current causal
    # group for this query. Only its predecessors enter the index scan.
    resident = window + 12 * (seq * row + 1024 * 132)
    reads = window + 12 * (2048 * row + 1023 * 132)
    assert per_replica_token_kv_read_bytes(m, seq, "bf16", 1, 8) == reads
    assert per_replica_kv_cache_bytes(m, seq, "bf16", 1, 8) == resident + 12 * 4 * 131 * 4


@pytest.mark.parametrize("key,dense", [("minimax3", 3), ("minimax-m3.1-flash", 0)])
def test_minimax_single_index_key_replicates_while_main_kv_shards(key, dense):
    m = MODELS[key]
    seq = 131072
    sparse = 60 - dense
    index = sparse * seq * 128 * 2
    row = 2 * 128 * 2  # one KV head at TP4
    assert per_replica_token_kv_cache_bytes(m, seq, "bf16", 1, 4) == 60 * seq * row + index
    assert per_replica_token_kv_read_bytes(m, seq, "bf16", 1, 4) == (
        (dense * seq + sparse * 2048) * row + index
    )


@pytest.mark.parametrize(
    "key,heads,layers,attention",
    [
        ("nem3s", 128, 40, 8),
        ("nemotron35-super-vl", 128, 40, 8),
        ("nemotron35-lightning", 64, 23, 6),
        ("nem3no", 64, 23, 6),
    ],
)
def test_mamba_matrix_and_grouped_convolution_follow_separate_precisions(
    key, heads, layers, attention
):
    m = auto_configured_model(MODELS[key], "bf16")
    assert m.attention_layer_count == m.kv_layer_count == attention
    for tp in (1, 8, 16):
        assert tp_supported(m, tp)
        channels = heads * 64 // tp
        conv = 3 * (channels + 2 * max(1, 8 // tp) * 128) * 2
        for precision, bpe in (("auto", 4), ("bf16", 2)):
            configured = replace(m, recurrent_precision=precision, cache_precision="fp8")
            expected = layers * (channels * 128 * bpe + conv)
            assert per_replica_recurrent_state_bytes(configured, "bf16", 1, tp) == expected


@pytest.mark.parametrize("key", [key for key in LAYER_PATTERNS if key.startswith("lfm2")])
def test_short_conv_uses_history_not_the_entire_kernel(key):
    m = MODELS[key]
    history = (m.layers - m.attention_layer_count) * m.hidden_size * 2
    assert m.short_conv_state_elements == history
    assert linear_attention_state_bytes(replace(m, cache_precision="fp8"), "fp8") == history * 2
    assert per_replica_recurrent_state_bytes(m, "bf16", 1, 4) == history * 2 / 4


def test_short_conv_stage_reserves_only_colocated_histories():
    m = MODELS["lfm2.5-350m"]
    row = 2 * 8 * 64 * 2
    history = 2 * 1024 * 2
    assert per_replica_kv_cache_bytes(m, 128000, "bf16", 2, 1) == (4 * 128000 * row + 4 * history)
    assert per_replica_recurrent_state_bytes(m, "bf16", 2, 1) == 6 * history


def test_pipeline_sums_state_and_kv_on_the_same_rank_even_when_peak_switches():
    m = auto_configured_model(MODELS["q08"], "bf16")
    state = 16 * 128 * 128 * 4 + 3 * (3 * 16 * 128) * 2
    row = 2 * 2 * 256 * 2
    for seq in (1, 131072):
        expected = max(seq * row + 5 * state, 2 * seq * row + 4 * state)
        assert per_replica_kv_cache_bytes(m, seq, "bf16", 4, 1) == expected
        assert per_replica_token_kv_read_bytes(m, seq, "bf16", 4, 1) == 2 * seq * row
        assert per_replica_recurrent_state_bytes(m, "bf16", 4, 1) == 5 * state
    # Uneven PP5 boundaries [0,4,9,14,19,24] put two full layers on the last rank.
    assert per_replica_kv_cache_bytes(m, 131072, "bf16", 5, 1) == 2 * 131072 * row + 3 * state


@pytest.mark.parametrize(
    "key,pp,global_layers,window_layers",
    [
        ("muse-glimmer-30b", 4, 4, 9),
        ("laguna-xs-2-1", 4, 3, 7),
        ("laguna-s-2-1", 8, 2, 4),
        ("beam-1.0-501b-a23b", 2, 5, 21),
        ("mellum2.1-12b-a2.5b-thinking", 2, 4, 10),
        ("gpt-oss-20b", 8, 2, 1),
        ("gpt-oss-120b", 4, 5, 4),
    ],
)
def test_pipeline_uses_actual_window_and_full_layer_counts(key, pp, global_layers, window_layers):
    m = MODELS[key]
    expected = (
        (global_layers * 131072 + window_layers * m.local_attention_window)
        * 4
        * m.kv_heads
        * m.head_dim
    )
    assert per_replica_kv_cache_bytes(m, 131072, "bf16", pp, 1) == expected


@pytest.mark.parametrize("key,tp", [("zaya1-8b", 16), ("laguna-xs-2-1", 24), ("laguna-s-2-1", 16)])
def test_tp_requires_integer_full_and_local_query_projections(key, tp):
    m = MODELS[key]
    assert tp_supported(m, 8)
    assert not tp_supported(m, tp)


def test_tp_checks_recurrent_axes_even_when_query_heads_align():
    m = MODELS["q4"]
    for field in ("linear_attention_heads", "linear_attention_k_heads"):
        assert not tp_supported(replace(m, **{field: 6}), 4)
