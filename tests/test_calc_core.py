import math
import unittest
from dataclasses import replace
from unittest.mock import patch

from calc import (
    UNBOUNDED_BATCH,
    EfficiencyParams,
    SpecRuntime,
    _active_weight_bytes,
    _attention_row_flops_per_head,
    _causal_attention_pairs,
    _compute_decode_core,
    _decode_attention_work,
    _decode_step_time,
    _dense_tp_oh,
    _prefill_attention_work,
    _sparse_indexer_work,
    attention_kv_read_bytes_for_sequence,
    attention_residual_scratch_bytes,
    communication_breakdown,
    compute_data,
    compute_data_capacity,
    compute_decode,
    compute_embedding,
    compute_memory,
    compute_prefill,
    effective_prefill_length,
    kv_cache_bytes_for_sequence,
    model_gpu_flops,
    optimize_spec_k,
    per_replica_kv_cache_bytes,
    per_replica_recurrent_state_bytes,
    per_replica_token_kv_cache_bytes,
    per_replica_token_kv_read_bytes,
    per_tp_linear_attention_state_bytes,
    resolve_spec_runtime,
    spec_acceptance_len,
    spec_finite_output_tau,
    valid_strategies,
)
from data import (
    DIST_PRESETS,
    GPU,
    GPUS,
    MODELS,
    EmbeddingProfile,
    Model,
    SpeculativeProfile,
    success_rate,
)
from engine.economics import (
    _cloud_price_per_m_in_preset,
    _deployment_capacity_for_profile,
    compute_revenue_projection,
)
from engine.inference.drafting import draft_pass_seconds
from engine.inference.overheads import fixed_paged_oh
from placement import get_deployed, resolve_deployment, retune_models
from presentation.charts import chart_user_pareto
from state import GpuPool, ModelAssignment, PlannerState, Project


class CoreCapacityMathTests(unittest.TestCase):
    def setUp(self):
        self.eff = EfficiencyParams()
        self.chat_in = DIST_PRESETS["Chat"]["in"]
        self.chat_out = DIST_PRESETS["Chat"]["out"]

    def test_mla_cache_stores_one_joint_latent_plus_rope_key(self):
        model = MODELS["glm53"]
        seq_len = 131_072
        expected = model.kv_layer_count * seq_len * (model.mla_kv_dim + model.mla_rope_dim) * 2
        expected += 21 * seq_len * (128 + 4)  # Independent FP8 IndexShare keys and scales.

        self.assertEqual(kv_cache_bytes_for_sequence(model, seq_len, "bf16"), expected)

        roomy_gpu = GPU("roomy", "Roomy", "nv", 2e12, 1e12, 1e12, 1e12, 1e12, 8)
        mem = compute_memory(model, 1, 1, roomy_gpu, 0.90, 2.0, "bf16", self.eff)
        self.assertIsNotNone(mem)
        self.assertEqual(mem.kv_per_token, kv_cache_bytes_for_sequence(model, 1, "bf16"))

    def test_linear_attention_state_uses_schema_head_shards(self):
        model = Model(
            "linear",
            "Linear",
            "Test",
            "#000",
            1,
            1,
            False,
            2,
            4,
            1,
            8,
            False,
            attention_layers=0,
            linear_attention_layers=2,
            linear_attention_heads=4,
            linear_attention_head_dim=8,
            linear_attention_k_heads=2,
            linear_attention_k_head_dim=4,
            linear_attention_conv_kernel=3,
        )

        recurrent = (4 * 8 * 4) / 4  # One rectangular V x K matrix per value head.
        convolution = 2 * ((4 * 8) / 4 + (2 * 2 * 4) / 2)
        expected = 2 * (recurrent + convolution) * 2
        self.assertEqual(per_tp_linear_attention_state_bytes(model, "bf16", 4), expected)

    def test_recurrent_state_is_split_from_token_growing_kv(self):
        model = Model(
            "hybrid",
            "Hybrid",
            "Test",
            "#000",
            1,
            1,
            False,
            2,
            4,
            1,
            8,
            False,
            attention_layers=1,
            linear_attention_layers=1,
            linear_attention_heads=4,
            linear_attention_head_dim=8,
            linear_attention_k_heads=2,
            linear_attention_k_head_dim=4,
            linear_attention_conv_kernel=3,
        )
        token_kv = per_replica_token_kv_cache_bytes(model, 100, "bf16", 1, 1)
        recurrent = per_replica_recurrent_state_bytes(model, "bf16", 1, 1)

        self.assertGreater(token_kv, 0)
        self.assertGreater(recurrent, 0)
        self.assertEqual(per_replica_kv_cache_bytes(model, 100, "bf16", 1, 1), token_kv + recurrent)

    def test_spec_verification_does_not_multiply_fixed_recurrent_state_by_k(self):
        model = Model(
            "recurrent",
            "Recurrent",
            "Test",
            "#000",
            1,
            1,
            False,
            1,
            1,
            1,
            4,
            False,
            attention_layers=0,
            linear_attention_layers=1,
            linear_attention_heads=1,
            linear_attention_head_dim=4,
        )
        gpu = GPU("fast", "Fast", "nv", 1e12, 1e12, 1e30, 1e30, 1e12, 8)
        eff = EfficiencyParams(
            bw_eff=1.0, comp_eff=1.0, overhead=0.0, paged_oh=0.0, moe_imbalance=1.0
        )
        profile = SpeculativeProfile(
            "parallel",
            "dflash",
            0.0,
            0,
            True,
            4,
            0.8,
            0.0,
            "https://example.com",
            "test",
        )
        spec = SpecRuntime(profile, 4, 0.8, 1.0, 1, 0.0, 0.0)
        recurrent = per_replica_recurrent_state_bytes(model, "bf16", 1, 1)

        with (
            patch("engine.inference.decode.SPEC_DRAFT_LAUNCH_OVERHEAD_S", 0.0),
            patch("engine.inference.decode.SPEC_SCHEDULER_OVERHEAD_S", 0.0),
            patch("engine.inference.decode.SPEC_REJECTION_SYNC_OVERHEAD_S", 0.0),
        ):
            cycle = _decode_step_time(model, 1, 1, 1, gpu, "bf16", 100, eff, spec=spec)

        # No attention KV exists, so k=4 still incurs exactly one recurrent load
        # and one final store, plus one target-weight read.
        expected = (model.active_weight_bytes("bf16") + 2 * recurrent) / gpu.effective_bw
        self.assertAlmostEqual(cycle, expected)

    def test_attention_residual_scratch_is_tp_and_pp_sharded(self):
        model = Model(
            "attnres",
            "AttnRes",
            "Test",
            "#000",
            1,
            1,
            False,
            4,
            4,
            4,
            8,
            False,
            hidden_dim=8,
            attention_residual_block_size=2,
        )
        # Four layers in two blocks retain three residual sources. PP2 owns half
        # the layer sources and TP2 sequence-shards the token activations.
        expected = 3 * 100 * 8 * 2 * 0.5 / 2
        self.assertEqual(attention_residual_scratch_bytes(model, 100, "bf16", 2, 2), expected)

    def test_attention_residual_scratch_reduces_prefill_batch_fit(self):
        base = Model(
            "plain",
            "Plain",
            "Test",
            "#000",
            1,
            1,
            False,
            4,
            4,
            4,
            8,
            False,
            hidden_dim=8192,
        )
        attnres = replace(base, key="attnres-fit", attention_residual_block_size=1)
        gpu = GPU("small", "Small", "nv", 2e8, 1e12, 1e30, 1e30, 1e12, 8)
        eff = EfficiencyParams(overhead=0.0, paged_oh=0.0)
        plain = compute_prefill(base, 1, 1, 1, 1, 1024, gpu, 1.0, 0.0, "bf16", eff)
        guarded = compute_prefill(attnres, 1, 1, 1, 1, 1024, gpu, 1.0, 0.0, "bf16", eff)

        self.assertIsNotNone(plain)
        self.assertIsNotNone(guarded)
        self.assertLess(guarded.max_batch, plain.max_batch)

    def test_sparse_attention_bounds_selected_tokens_and_models_indexer_work(self):
        model = Model(
            "sparse",
            "Sparse",
            "Test",
            "#000",
            1,
            1,
            False,
            4,
            8,
            8,
            16,
            False,
            sparse_attention_top_k=32,
            sparse_indexer_heads=2,
            sparse_indexer_head_dim=4,
            sparse_indexer_layers=2,
        )
        pr = 3
        seq = 128
        selected_attention = 4 * pr * 4 * (8 * 16) * 32
        decode_indexer = 2 * pr * 2 * (2 * 4) * seq
        prefill_indexer = decode_indexer * seq
        # Causal sparse prefill: query p can select at most min(p + 1, top_k)
        # positions — a trapezoid once the prompt exceeds top_k.
        causal_selected = 4 * pr * 4 * (8 * 16) * (128 * 32 - 32 * 31 / 2)

        self.assertEqual(
            _decode_attention_work(model, pr, seq, 1),
            selected_attention + decode_indexer,
        )
        self.assertEqual(
            _prefill_attention_work(model, pr, seq, 1),
            causal_selected + prefill_indexer,
        )

        short_seq = 16
        short_selected_attention = 4 * pr * 4 * (8 * 16) * short_seq
        short_indexer = 2 * pr * 2 * (2 * 4) * short_seq
        self.assertEqual(
            _decode_attention_work(model, pr, short_seq, 1),
            short_selected_attention + short_indexer,
        )

    def test_indexpool_compresses_index_keys_without_compressing_main_kv(self):
        model = Model(
            "indexpool",
            "IndexPool",
            "Test",
            "#000",
            1,
            1,
            False,
            2,
            4,
            1,
            8,
            True,
            mla_kv_dim=8,
            mla_rope_dim=2,
            attention_layers=2,
            kv_layers=2,
            sparse_attention_top_k=32,
            sparse_indexer_heads=2,
            sparse_indexer_head_dim=4,
            sparse_indexer_layers=2,
            sparse_indexer_compression_ratio=4,
            sparse_indexer_cache_elements_per_compressed_token=8,
        )
        pr = 3
        seq = 65
        compressed_rows = math.ceil(seq / 4)
        main_row_bytes = (8 + 2) * 2
        indexer_bytes = 2 * compressed_rows * 8 * 2
        expected_resident = 2 * seq * main_row_bytes + indexer_bytes
        expected_read = 2 * 32 * main_row_bytes + indexer_bytes
        expected_decode_indexer_work = 2 * pr * 2 * 4 * 2 * compressed_rows

        self.assertEqual(kv_cache_bytes_for_sequence(model, seq, "bf16"), expected_resident)
        self.assertEqual(attention_kv_read_bytes_for_sequence(model, seq, "bf16"), expected_read)
        self.assertEqual(
            _sparse_indexer_work(model, pr, seq, prefill=False),
            expected_decode_indexer_work,
        )
        self.assertEqual(
            _sparse_indexer_work(model, pr, seq, prefill=True),
            expected_decode_indexer_work * seq,
        )

    def test_compressed_attention_separates_residency_from_decode_reads(self):
        model = Model(
            "compressed",
            "Compressed",
            "Test",
            "#000",
            1,
            1,
            False,
            3,
            4,
            1,
            8,
            True,
            mla_kv_dim=8,
            mla_rope_dim=2,
            sparse_attention_top_k=32,
            sparse_indexer_heads=2,
            sparse_indexer_head_dim=4,
            sparse_indexer_layers=1,
            attention_compression_ratios=(0, 4, 128),
            compressed_attention_window=128,
            compressed_attention_indexer_ratio=4,
            sparse_indexer_cache_bytes_per_token=132,
        )
        seq = 8192
        main_row_bytes = (8 + 2) * 2
        indexer_bytes = (seq // 4) * 132
        resident_rows = 128 + (128 + seq // 4) + (128 + seq // 128)
        read_rows = 128 + (128 + 32) + (128 + seq // 128)
        expected_resident = resident_rows * main_row_bytes + indexer_bytes
        expected_read = read_rows * main_row_bytes + indexer_bytes

        self.assertEqual(kv_cache_bytes_for_sequence(model, seq, "bf16"), expected_resident)
        self.assertEqual(attention_kv_read_bytes_for_sequence(model, seq, "bf16"), expected_read)
        self.assertLess(expected_read, expected_resident)
        self.assertEqual(
            per_replica_token_kv_cache_bytes(model, seq, "bf16", 1, 1),
            expected_resident,
        )
        self.assertEqual(
            per_replica_token_kv_read_bytes(model, seq, "bf16", 1, 1),
            expected_read,
        )

    def test_deepseek_v4_flash_batch_routing_at_same_tp8_topology(self):
        gpu = GPUS["H100"]
        qwen = MODELS["qwen38-27b"]
        deepseek = MODELS["deepseek-v4-flash"]
        topology = (8, 1, 1)

        self.assertIn(
            topology,
            valid_strategies(deepseek, 8, gpu, 0.90, 4.0, "bf16"),
        )
        qwen_decode = compute_decode(
            qwen,
            topology[0],
            topology[1],
            32,
            topology[2],
            gpu,
            0.90,
            4.0,
            "bf16",
            self.chat_in,
            self.chat_out,
            self.eff,
        )
        deepseek_decode = compute_decode(
            deepseek,
            topology[0],
            topology[1],
            32,
            topology[2],
            gpu,
            0.90,
            4.0,
            "bf16",
            self.chat_in,
            self.chat_out,
            self.eff,
        )

        self.assertIsNotNone(qwen_decode)
        self.assertIsNotNone(deepseek_decode)
        # A smaller active parameter count no longer guarantees higher throughput.
        # At 32 positions the union of top-6 experts dominates the bandwidth term.
        self.assertLess(_active_weight_bytes(deepseek, "bf16"), _active_weight_bytes(qwen, "bf16"))
        self.assertGreater(
            _active_weight_bytes(deepseek, "bf16", positions=32),
            _active_weight_bytes(qwen, "bf16", positions=32),
        )
        self.assertLess(deepseek_decode.tps, qwen_decode.tps)

    def test_local_and_global_kv_heads_are_sharded_independently(self):
        model = Model(
            "split-kv",
            "Split KV",
            "Test",
            "#000",
            1,
            1,
            False,
            2,
            8,
            8,
            128,
            False,
            local_attention_layers=1,
            local_attention_window=10,
            local_kv_heads=2,
            local_kv_head_dim=64,
            global_kv_heads=8,
            global_head_dim=128,
        )
        # TP4 shards the 8-head global cache four ways, but the 2-head local
        # cache only two ways and therefore duplicates it across two ranks.
        global_cache = 1000 * (2 * 8 * 128) / 4
        local_cache = 10 * (2 * 2 * 64) / 2
        self.assertEqual(
            per_replica_kv_cache_bytes(model, 1000, "bf16", 1, 4),
            (global_cache + local_cache) * 2,
        )

    def test_glm53_indexshare_reduces_long_context_indexer_work(self):
        glm53 = MODELS["glm53"]
        full_indexers = replace(glm53, key="glm53-full-indexer", sparse_indexer_layers=78)
        seq = 1024 * 1024
        full_flops = 2 * full_indexers.active_params + _decode_attention_work(
            full_indexers, 1, seq, 1
        )
        shared_flops = 2 * glm53.active_params + _decode_attention_work(glm53, 1, seq, 1)

        self.assertGreater(full_flops, shared_flops)

    def test_dense_tp_models_two_all_reduces_per_layer(self):
        model = Model("tiny", "Tiny", "Test", "#000", 1, 1, False, 4, 4, 4, 8, False)
        gpu = GPU("gpu", "GPU", "nv", 1e12, 1e12, 1e12, 1e12, 200e9, 8)
        batch_tokens = 7
        tp = 2
        collective_bw = gpu.scale_up_collective_bw * self.eff.bw_eff
        msg = batch_tokens * model.hidden_size * 2
        per_collective = msg * 2 * (tp - 1) / (tp * collective_bw)
        expected = model.layers * 2 * (per_collective + 3e-6) * (1 - self.eff.ar_overlap)

        self.assertAlmostEqual(
            _dense_tp_oh(tp, 1, batch_tokens, model, gpu, self.eff.bw_eff, self.eff.ar_overlap),
            expected,
        )

    def test_moe_communication_discloses_unmodeled_expert_parallelism(self):
        model = Model("moe", "MoE", "Test", "#000", 8, 2, True, 2, 2, 2, 8, False)
        comm = communication_breakdown(model, 1, 1, 1, 128, GPUS["H100"], self.eff)

        self.assertTrue(comm.expert_parallel_unmodeled)
        self.assertFalse(comm.ep_advisory)

    def test_attention_counts_qk_and_av_matmuls(self):
        model = Model("tiny", "Tiny", "Test", "#000", 1, 1, False, 1, 1, 1, 8, False)

        self.assertEqual(_decode_attention_work(model, 3, 16, 1), 4 * 3 * 1 * 8 * 16)
        # Causal decoder prefill attends the triangle, not the rectangle:
        # sum_{p<16} (p + 1) = 16*17/2 key positions per query head.
        self.assertEqual(_prefill_attention_work(model, 3, 16, 1), 4 * 3 * 1 * 8 * 16 * 17 / 2)
        # Bidirectional (embedding) prefill still pays the full rectangle.
        self.assertEqual(
            _prefill_attention_work(model, 3, 16, 1, causal=False), 4 * 3 * 1 * 8 * 16 * 16
        )

    def test_prefill_attention_causal_window_bounded(self):
        # Sliding-window layers: full triangle below the window, windowed
        # trapezoid above it.
        window = 1024.0
        short = _causal_attention_pairs(512, window)
        long = _causal_attention_pairs(4096, window)

        self.assertEqual(short, 512 * 513 / 2)
        self.assertEqual(long, 4096 * 1024 - 1024 * 1023 / 2)
        self.assertLess(long, 4096 * 1024)

    def test_mla_decode_attention_uses_latent_row_width(self):
        # DeepSeek V4 rotates the last 64 channels of the shared 512-wide row.
        model = MODELS["deepseek-v4-pro"]
        row = _attention_row_flops_per_head(model)
        self.assertEqual(row, 4.0 * 512)
        self.assertEqual(_decode_attention_work(model, 1, 0, 1), 0.0)

        glm5 = MODELS["glm53"]
        # Conventional absorbed MLA concatenates a separate RoPE key.
        self.assertEqual(_attention_row_flops_per_head(glm5), 2.0 * (2 * 512 + 64))
        seq = 8000
        work = _decode_attention_work(glm5, 1, seq, 1)
        indexer = 2 * 1 * 32 * 128 * 1.0 * 21 * seq
        main = 78 * 64 * 2.0 * (2 * 512 + 64) * 2048
        self.assertAlmostEqual(work, main + indexer, delta=work * 1e-9)

    def test_decode_does_not_activate_idle_dp_replicas(self):
        model = MODELS["q08"]
        gpu = GPUS["H100"]
        dp1 = compute_decode(
            model, 1, 1, 1, 1, gpu, 0.90, 2.0, "bf16", self.chat_in, self.chat_out, self.eff
        )
        dp8 = compute_decode(
            model, 1, 1, 1, 8, gpu, 0.90, 2.0, "bf16", self.chat_in, self.chat_out, self.eff
        )

        self.assertIsNotNone(dp1)
        self.assertIsNotNone(dp8)
        self.assertEqual(dp8.tps, dp1.tps)
        self.assertEqual(dp8.step_ms, dp1.step_ms)
        self.assertEqual(dp8.max_slots, dp1.max_slots * 8)

    def test_prefill_attention_is_causal_half_rectangle(self):
        model = MODELS["l8"]
        seq = 4096

        causal = _prefill_attention_work(model, 1, seq, 1)
        bidirectional = _prefill_attention_work(model, 1, seq, 1, causal=False)

        # Causal pairs = seq*(seq+1)/2 vs the full seq*seq rectangle, so the
        # two differ by exactly one causal edge of seq queries.
        width = model.attention_query_head_count * model.head_dim
        self.assertEqual(bidirectional - 2 * causal, -4 * model.layers * width * seq)
        self.assertAlmostEqual(
            causal,
            4 * model.layers * width * seq * (seq + 1) / 2,
            delta=causal * 1e-9,
        )

    def test_decode_sums_uneven_replica_loads(self):
        model = MODELS["q08"]
        gpu = GPUS["H100"]
        one = compute_decode(
            model, 1, 1, 1, 1, gpu, 0.90, 2.0, "bf16", self.chat_in, self.chat_out, self.eff
        )
        two = compute_decode(
            model, 1, 1, 2, 1, gpu, 0.90, 2.0, "bf16", self.chat_in, self.chat_out, self.eff
        )
        nine_on_eight = compute_decode(
            model, 1, 1, 9, 8, gpu, 0.90, 2.0, "bf16", self.chat_in, self.chat_out, self.eff
        )

        self.assertIsNotNone(one)
        self.assertIsNotNone(two)
        self.assertIsNotNone(nine_on_eight)
        self.assertAlmostEqual(nine_on_eight.tps, 7 * one.tps + two.tps, delta=5)
        self.assertEqual(nine_on_eight.step_ms, two.step_ms)

    def test_decode_latency_is_full_inter_token_step(self):
        result = compute_decode(
            MODELS["q08"],
            1,
            1,
            64,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            self.chat_in,
            self.chat_out,
            self.eff,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.lat, result.step_ms)
        self.assertAlmostEqual(result.lat, 1000.0 / (result.tps / 64), delta=0.02)

    def _pipeline_decode_sweep(self, users_sweep=(1, 2, 4, 8, 16, 32, 64)):
        model = MODELS["kimi-k3"]
        gpu = GPUS["B300"]
        results = []
        for users in users_sweep:
            result = compute_decode(
                model,
                4,
                18,
                users,
                1,
                gpu,
                0.90,
                2.0,
                "bf16",
                self.chat_in,
                self.chat_out,
                self.eff,
            )
            self.assertIsNotNone(result)
            results.append((users, result))
        return results

    def test_pipeline_decode_does_not_accelerate_each_user_with_concurrency(self):
        # Assert on ``lat`` rather than ``tps / users``.  ``tps`` is a rounded
        # integer, so ``tps / users`` wobbles by up to ``0.5 / users`` and a
        # strict monotonicity check on it fails on rounding alone even when the
        # underlying per-token latency is exactly flat.
        latencies = [result.lat for _, result in self._pipeline_decode_sweep()]

        self.assertTrue(
            all(later >= earlier for earlier, later in zip(latencies, latencies[1:])),
            f"per-token latency improved with concurrency: {latencies}",
        )

    def test_pipeline_decode_throughput_matches_latency_identity(self):
        # ``tps`` and ``lat`` are two views of one cycle time.  A change that
        # speeds up aggregate throughput without moving latency (or vice versa)
        # would make the chart tooltip self-contradictory, so pin the identity.
        for users, result in self._pipeline_decode_sweep():
            with self.subTest(users=users):
                self.assertAlmostEqual(
                    result.tps / users, 1000.0 / result.lat, delta=0.5 / users + 0.02
                )

    def test_pipeline_decode_aggregate_throughput_grows_with_concurrency(self):
        # The regression this guards: charging batch-proportional work once per
        # stage *and* once per traversal made an 8-stage pipeline no faster in
        # aggregate than a single stage.  Adding users must never reduce total
        # tokens/s while the batch still fits.
        totals = [result.tps for _, result in self._pipeline_decode_sweep()]

        self.assertTrue(
            all(later >= earlier for earlier, later in zip(totals, totals[1:])),
            f"aggregate throughput fell as concurrency rose: {totals}",
        )

    def test_pipeline_parallel_amortizes_weights_worse_than_tensor_parallel(self):
        # PP reads each stage's full weight slice per microbatch, so at equal
        # GPU count it must not beat TP on a weight-bound decode.  This is the
        # guard against "fixing" the regression above by deleting the traversal.
        model = MODELS["q08"]
        gpu = GPUS["H100"]
        kwargs = dict(
            mu=0.90,
            profiled_non_kv_gb=2.0,
            prec="bf16",
            in_dist=self.chat_in,
            out_dist=self.chat_out,
            eff=self.eff,
        )
        for users in (8, 64, 256):
            with self.subTest(users=users):
                tp2 = compute_decode(model, 2, 1, users, 1, gpu, **kwargs)
                pp2 = compute_decode(model, 1, 2, users, 1, gpu, **kwargs)
                self.assertIsNotNone(tp2)
                self.assertIsNotNone(pp2)
                self.assertLessEqual(pp2.tps, tp2.tps)
                self.assertGreaterEqual(pp2.lat, tp2.lat)

    def test_pipeline_fill_drain_prevents_batch_one_speedup(self):
        model = MODELS["q08"]
        gpu = GPUS["H100"]
        pp1 = compute_prefill(model, 1, 1, 1, 1, 8192, gpu, 0.90, 2.0, "bf16", self.eff)
        pp2 = compute_prefill(model, 1, 2, 1, 1, 8192, gpu, 0.90, 2.0, "bf16", self.eff)

        self.assertIsNotNone(pp1)
        self.assertIsNotNone(pp2)
        self.assertGreaterEqual(pp2.service_time, pp1.service_time)

    def test_pipeline_fit_uses_busiest_remainder_stage(self):
        model = Model("three", "Three layer", "Test", "#000", 9, 9, False, 3, 1, 1, 8, False)
        gpu = GPU("tiny", "Tiny", "nv", 10, 1e12, 1e12, 1e12, 1e12, 2)

        # Average PP2 weights would be 9 bytes/GPU, but the two-layer stage owns 12.
        self.assertNotIn((1, 2, 1), valid_strategies(model, 2, gpu, 1.0, 0.0, "bf16"))

    def test_context_limit_drives_capability_and_rejection(self):
        legacy = MODELS["mi7"]
        self.assertEqual(legacy.max_context_tokens, 32768)
        self.assertNotIn("ctx_128k", legacy.capabilities)
        self.assertIn("ctx_128k", MODELS["q08"].capabilities)
        self.assertIsNone(
            compute_prefill(legacy, 1, 1, 1, 1, 32769, GPUS["H100"], 0.90, 2.0, "bf16", self.eff)
        )

    def test_end_to_end_context_rejects_prompt_plus_output(self):
        legacy = MODELS["mi7"]
        result = compute_data(
            legacy,
            (1, 1, 1),
            (1, 1, 1),
            1,
            32_000,
            1_000,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            0.0,
            self.eff,
            self.eff,
        )
        self.assertIsNone(result)

    def test_prefix_hit_does_not_inflate_prefill_batch_fit(self):
        # A cached prefix removes prefill compute but not KV residency, so the
        # per-sequence memory fit must not improve with the hit rate.
        model = MODELS["q08"]
        gpu = GPUS["H100"]

        for hit_rate in (0.0, 0.5, 0.9):
            miss_len = effective_prefill_length(2048, hit_rate)
            result = compute_prefill(
                model,
                1,
                1,
                8,
                1,
                miss_len,
                gpu,
                0.90,
                2.0,
                "bf16",
                self.eff,
                kv_residency_seq_len=2048,
            )
            self.assertIsNotNone(result)
            # Exact target weights retain vision and reduce the available KV budget.
            self.assertEqual(result.max_batch, 1897)

        # Without the residency override the call keeps its miss-length-only
        # semantics and overstates how many prompts fit.
        legacy = compute_prefill(
            model,
            1,
            1,
            8,
            1,
            effective_prefill_length(2048, 0.5),
            gpu,
            0.90,
            2.0,
            "bf16",
            self.eff,
        )
        self.assertEqual(legacy.max_batch, 2950)

    def test_full_prefix_hit_residency_is_bounded(self):
        model = MODELS["q08"]
        gpu = GPUS["H100"]

        result = compute_prefill(
            model,
            1,
            1,
            8,
            1,
            0,
            gpu,
            0.90,
            2.0,
            "bf16",
            self.eff,
            kv_residency_seq_len=2048,
        )

        self.assertIsNotNone(result)
        self.assertTrue(math.isfinite(result.rps))
        self.assertGreater(result.service_time, 0.0)  # Final prompt logits are recomputed.
        # Not the unbounded sentinel: residency still caps concurrent prompts.
        self.assertLess(result.max_batch, UNBOUNDED_BATCH)
        self.assertEqual(result.max_batch, 1897)

    def test_attached_drafter_pays_prefill_prompt_pass(self):
        # EAGLE-3 seeds a neural drafter. N-gram lookups need no second model.
        model = MODELS["l8"]
        gpu = GPUS["H100"]
        eagle = resolve_spec_runtime(model, "eagle3", 3, 0.0, "bf16")
        mtpless = resolve_spec_runtime(model, "ngram", 4, 0.0, "bf16")

        base = compute_prefill(model, 1, 1, 8, 1, 4096, gpu, 0.90, 2.0, "bf16", self.eff)
        with_eagle = compute_prefill(
            model, 1, 1, 8, 1, 4096, gpu, 0.90, 2.0, "bf16", self.eff, eagle
        )
        with_ngram = compute_prefill(
            model, 1, 1, 8, 1, 4096, gpu, 0.90, 2.0, "bf16", self.eff, mtpless
        )

        self.assertIsNotNone(base)
        self.assertIsNotNone(with_eagle)
        self.assertIsNotNone(with_ngram)
        draft = draft_pass_seconds(
            model, gpu, "bf16", 1, 1, self.eff, eagle, 8, 4096, 4096, prefill=True
        )
        self.assertGreater(draft, 0)
        overhead = 1 + self.eff.overhead * 1.3 + fixed_paged_oh(4096, self.eff, 0.35)
        self.assertAlmostEqual(with_eagle.service_time - base.service_time, draft * overhead)
        self.assertAlmostEqual(
            with_ngram.service_time, base.service_time, delta=base.service_time * 1e-9
        )
        # Drafter weights plus the KV overhead shrink the prompt budget.
        self.assertLess(with_eagle.max_batch, base.max_batch)

    def test_native_mtp_prefill_charges_draft_prompt_and_residency(self):
        model = MODELS["g31"]
        mtp = resolve_spec_runtime(model, "mtp", 1, 0.0, "fp8")

        base = compute_prefill(model, 8, 1, 8, 1, 4096, GPUS["H200"], 0.90, 2.0, "fp8", self.eff)
        with_mtp = compute_prefill(
            model, 8, 1, 8, 1, 4096, GPUS["H200"], 0.90, 2.0, "fp8", self.eff, mtp
        )

        self.assertIsNotNone(base)
        self.assertIsNotNone(with_mtp)
        # The MTP cache must be seeded even when target hidden states are shared.
        self.assertGreater(with_mtp.service_time, base.service_time)
        self.assertLess(with_mtp.max_batch, base.max_batch)

    def test_full_prefix_hit_is_finite(self):
        result = compute_prefill(
            MODELS["q08"],
            1,
            1,
            8,
            1,
            0,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            self.eff,
        )

        self.assertIsNotNone(result)
        self.assertTrue(math.isfinite(result.rps))
        self.assertEqual(result.service_time, 0.0)

        end_to_end = compute_data(
            MODELS["q08"],
            (1, 1, 1),
            (1, 1, 1),
            8,
            2048,
            32,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            1.0,
            self.eff,
            self.eff,
        )
        self.assertIsNotNone(end_to_end)
        self.assertTrue(math.isfinite(end_to_end.rps))

    def test_independent_pd_layouts_are_rejected_without_separate_pools(self):
        args = (MODELS["q08"], (1, 1, 2), (2, 1, 1), 2, 2048, 32, GPUS["H100"], 0.90, 2.0, "bf16")

        self.assertIsNone(compute_data(*args, 0.0, self.eff, self.eff))
        self.assertEqual(
            compute_data_capacity(
                MODELS["q08"],
                (1, 1, 2),
                (2, 1, 1),
                2048,
                32,
                GPUS["H100"],
                0.90,
                2.0,
                "bf16",
                0.0,
                self.eff,
                self.eff,
            ),
            0,
        )

    def test_retune_co_locates_prefill_and_decode_layouts(self):
        assignment = ModelAssignment(
            2, "q08", 1, 2, 2, 1, "bf16", prefill_tp=1, prefill_pp=1, prefill_dp=2
        )
        state = PlannerState(gpus=[GpuPool(1, "H100", 2)], models=[assignment])

        self.assertEqual(get_deployed(state, "prefill"), [])
        self.assertEqual(get_deployed(state, "decode"), [])
        retune_models(state, preserve_existing=True)

        self.assertEqual(
            (assignment.prefill_tp, assignment.prefill_pp, assignment.prefill_dp),
            (assignment.tp, assignment.pp, assignment.dp),
        )
        self.assertEqual(len(get_deployed(state, "prefill")), 1)
        self.assertEqual(len(get_deployed(state, "decode")), 1)

    def test_embedding_pp_distinguishes_uneven_stage_interval_from_traversal(self):
        model = Model(
            "embed",
            "Embed",
            "Test",
            "#000",
            3e6,
            3e6,
            False,
            3,
            3,
            3,
            8,
            False,
            embedding_profile=EmbeddingProfile("Embed", "single", 8, 128, "test", "test"),
        )
        gpu = GPUS["H100"]
        eff = EfficiencyParams(overhead=0.0, paged_oh=0.0)
        seq = 16
        result = compute_embedding(model, (1, 2, 1), 1, seq, gpu, 1.0, 0.0, "bf16", eff)

        self.assertIsNotNone(result)
        ffn = 2 * model.active_params * seq
        att = _prefill_attention_work(model, 1, seq, 1, causal=False)
        compute_time = (ffn + att) / (model_gpu_flops(gpu, model, "bf16") * eff.comp_eff)
        memory_time = _active_weight_bytes(model, "bf16") / (gpu.effective_bw * eff.bw_eff)
        output_time = result.output_bytes_per_input / (gpu.effective_bw * eff.bw_eff)
        comm = communication_breakdown(model, 1, 2, seq, seq, gpu, eff)
        layers = max(compute_time, memory_time)
        serial = output_time + comm.pp_boundary
        self.assertAlmostEqual(result.service_time, layers + serial, places=14)
        self.assertAlmostEqual(result.batch_interval, layers * 2 / 3 + serial, places=14)
        self.assertAlmostEqual(result.rps, 1 / result.batch_interval, places=2)


class ProjectionMathTests(unittest.TestCase):
    def test_cloud_price_includes_expected_retry_attempts(self):
        profile = {"in_len": 1000, "out_len": 200, "tokens_per_request": 1200}
        info, effective_pm = _cloud_price_per_m_in_preset(0.10, 0.80, 0.0, profile, 0.0, "current")

        self.assertIsNotNone(info)
        raw_pm = (
            1000 * info["in_per_m"] + (200 / info["token_efficiency"]) * info["out_per_m"]
        ) / 1200
        expected_success = success_rate(info["quality"], 0.10)
        self.assertAlmostEqual(info["success_rate"], expected_success)
        self.assertAlmostEqual(effective_pm, raw_pm / expected_success)

    def test_cloud_long_context_tier_uses_input_threshold_and_absolute_prices(self):
        cloud = {
            "vendor": "Test",
            "quality": 1.0,
            "token_efficiency": 1.0,
            "capabilities": (),
            "in_per_m": 1.0,
            "cached_in_per_m": 0.5,
            "out_per_m": 2.0,
            "long_context_threshold_tokens": 1000,
            "long_context_in_per_m": 3.0,
            "long_context_cached_in_per_m": 1.5,
            "long_context_out_per_m": 4.0,
        }
        at_threshold = {"in_len": 1000, "out_len": 10000, "tokens_per_request": 11000}
        above_threshold = {"in_len": 1001, "out_len": 9999, "tokens_per_request": 11000}

        with patch(
            "engine.economics.cloud_policy.effective_corpo_models",
            return_value=[("tiered", cloud)],
        ):
            normal, normal_pm = _cloud_price_per_m_in_preset(
                0.0, 0.0, 0.0, at_threshold, 0.5, "test"
            )
            tiered, tiered_pm = _cloud_price_per_m_in_preset(
                0.0, 0.0, 0.0, above_threshold, 0.5, "test"
            )

        self.assertFalse(normal["long_context_pricing_applied"])
        self.assertTrue(tiered["long_context_pricing_applied"])
        self.assertEqual(tiered["effective_in_per_m"], 3.0)
        self.assertEqual(tiered["effective_cached_in_per_m"], 1.5)
        self.assertEqual(tiered["effective_out_per_m"], 4.0)
        self.assertGreater(tiered_pm, normal_pm)

    def test_completed_retry_adjusted_work_is_not_value_discounted_twice(self):
        state = PlannerState(
            gpus=[GpuPool(1, "H100", 1, cost_per_gpu_hour=0.01)],
            models=[ModelAssignment(2, "q08", 1, 1, 1, 1, "bf16")],
            projects=[Project(3, "Easy", 0.10, 1_000_000, 100.0, min_success_rate=0.50)],
        )
        retune_models(state, preserve_existing=False)

        row = compute_revenue_projection(state, include_recommendations=False)["projects"][0]
        value_basis = row["wtp_per_m"] if row["cloud_blocked"] else row["cloud_pm"]
        self.assertAlmostEqual(row["value_served"], row["served"] / 1e6 * value_basis)

    def test_shape_specific_capacity_is_recomputed(self):
        state = PlannerState(
            gpus=[GpuPool(1, "H100", 1, cost_per_gpu_hour=1.0)],
            models=[ModelAssignment(2, "q08", 1, 1, 1, 1, "bf16")],
        )
        retune_models(state, preserve_existing=False)
        am = state.models[0]
        gpu = state.gpus[0].gpu
        short = {"in_len": 256, "out_len": 32, "tokens_per_request": 288}
        long = {"in_len": 16_384, "out_len": 1024, "tokens_per_request": 17_408}

        short_cap, short_rps = _deployment_capacity_for_profile(state, am, gpu, short, 1.0)
        long_cap, long_rps = _deployment_capacity_for_profile(state, am, gpu, long, 1.0)
        self.assertGreater(short_cap, 0)
        self.assertGreater(long_cap, 0)
        self.assertNotEqual(short_cap, long_cap)
        self.assertGreater(short_rps, long_rps)

        # Eight useful output tokens expand to 184. At 32 useful tokens
        # this model becomes decode-bound and cache hits cannot raise RPS.
        prefill_heavy = {"in_len": 16_384, "out_len": 8, "tokens_per_request": 16_392}
        uncached_cap, _ = _deployment_capacity_for_profile(state, am, gpu, prefill_heavy, 1.0, 0.0)
        cached_cap, _ = _deployment_capacity_for_profile(state, am, gpu, prefill_heavy, 1.0, 0.8)
        self.assertGreater(cached_cap, uncached_cap)


class SpeculativeDecodingMathTests(unittest.TestCase):
    def setUp(self):
        self.eff = EfficiencyParams()
        self.chat_in = DIST_PRESETS["Chat"]["in"]
        self.chat_out = DIST_PRESETS["Chat"]["out"]

    def decode(self, model, tp, pp, bs, dp, gpu, prec, spec=None):
        return compute_decode(
            model,
            tp,
            pp,
            bs,
            dp,
            gpu,
            0.90,
            2.0,
            prec,
            self.chat_in,
            self.chat_out,
            self.eff,
            spec,
        )

    def test_acceptance_len_chain_formula(self):
        # DeepSeek-V3: 87.5% single-token acceptance -> 1.875 tokens per cycle.
        self.assertAlmostEqual(spec_acceptance_len(0.875, 1), 1.875)
        self.assertAlmostEqual(spec_acceptance_len(0.0, 5), 1.0)
        self.assertAlmostEqual(spec_acceptance_len(0.5, 3), (1 - 0.5**4) / 0.5)
        self.assertGreater(spec_acceptance_len(0.8, 3), spec_acceptance_len(0.6, 3))
        self.assertGreater(spec_acceptance_len(0.6, 5), spec_acceptance_len(0.6, 3))
        self.assertEqual(spec_acceptance_len(1.0, 3), 4.0)

    def test_finite_outputs_do_not_receive_asymptotic_spec_speedup(self):
        model = MODELS["l8"]
        eagle = resolve_spec_runtime(model, "eagle3", 0, 0.0, "bf16")
        one = _compute_decode_core(
            model,
            1,
            1,
            1,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            512,
            1,
            self.eff,
            spec=eagle,
        )
        short = _compute_decode_core(
            model,
            1,
            1,
            1,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            512,
            4,
            self.eff,
            spec=eagle,
        )
        long = _compute_decode_core(
            model,
            1,
            1,
            1,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            512,
            256,
            self.eff,
            spec=eagle,
        )
        self.assertEqual(spec_finite_output_tau(0.8, 3, 1), 1.0)
        self.assertEqual(one.spec_speedup, 1.0)
        self.assertLess(short.spec_speedup, long.spec_speedup)

    def test_spec_speedup_erodes_with_long_context_kv_verification(self):
        l8 = MODELS["l8"]
        eagle = resolve_spec_runtime(l8, "eagle3", 0, 0.0, "bf16")
        short = _compute_decode_core(
            l8,
            1,
            1,
            1,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            128,
            256,
            self.eff,
            spec=eagle,
        )
        long = _compute_decode_core(
            l8,
            1,
            1,
            1,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            65536,
            256,
            self.eff,
            spec=eagle,
        )
        self.assertLess(long.spec_speedup, short.spec_speedup)

    def test_resolve_spec_runtime_off_unknown_and_overrides(self):
        ds3 = MODELS["g31"]
        self.assertIsNone(resolve_spec_runtime(ds3, "off", 0, 0.0, "fp8"))
        self.assertIsNone(resolve_spec_runtime(ds3, "bogus", 0, 0.0, "fp8"))

        mtp = resolve_spec_runtime(ds3, "mtp", 0, 0.0, "fp8")
        self.assertEqual(mtp.k, 2)
        self.assertEqual(mtp.passes, 2)
        self.assertAlmostEqual(mtp.tau, 2.074)
        self.assertGreater(mtp.draft_weight_bytes, 0.0)

        # Explicit k drives autoregressive passes; alpha override replaces the profile value.
        eagle = resolve_spec_runtime(MODELS["l8"], "eagle3", 8, 0.5, "bf16")
        self.assertEqual(eagle.k, 8)
        self.assertEqual(eagle.passes, 8)
        self.assertAlmostEqual(eagle.alpha, 0.5)

        # Block-diffusion drafters emit the whole block in one pass at any k.
        dflash = resolve_spec_runtime(MODELS["g31"], "dflash", 8, 0.0, "fp8")
        self.assertEqual(dflash.passes, 1)
        self.assertEqual(dflash.k, 7)

    def test_spec_off_matches_baseline_exactly(self):
        l8 = MODELS["l8"]
        base = self.decode(l8, 1, 1, 4, 1, GPUS["H100"], "bf16")
        off = self.decode(
            l8, 1, 1, 4, 1, GPUS["H100"], "bf16", resolve_spec_runtime(l8, "off", 0, 0.0, "bf16")
        )
        self.assertEqual((base.tps, base.lat, base.max_slots), (off.tps, off.lat, off.max_slots))
        self.assertEqual(off.spec_tau, 0.0)
        self.assertEqual(off.spec_speedup, 1.0)

    def test_speedup_monotone_in_acceptance_alpha(self):
        l8 = MODELS["l8"]
        speedups = []
        for alpha in (0.4, 0.6, 0.8):
            spec = resolve_spec_runtime(l8, "eagle3", 0, alpha, "bf16")
            speedups.append(self.decode(l8, 1, 1, 1, 1, GPUS["H100"], "bf16", spec).spec_speedup)
        self.assertLess(speedups[0], speedups[1])
        self.assertLess(speedups[1], speedups[2])
        self.assertGreater(speedups[0], 1.0)

    def test_ngram_adds_zero_memory_and_may_slow_unrepetitive_workloads(self):
        l8 = MODELS["l8"]
        ngram = resolve_spec_runtime(l8, "ngram", 0, 0.0, "bf16")
        self.assertEqual(ngram.draft_weight_bytes, 0.0)
        self.assertEqual(ngram.profile.kv_overhead, 0.0)

        base_mem = compute_memory(l8, 1, 1, GPUS["H100"], 0.90, 2.0, "bf16", self.eff)
        spec_mem = compute_memory(l8, 1, 1, GPUS["H100"], 0.90, 2.0, "bf16", self.eff, ngram)
        self.assertEqual(base_mem.weights, spec_mem.weights)
        self.assertEqual(base_mem.kv_budget, spec_mem.kv_budget)

        base = self.decode(l8, 1, 1, 4, 1, GPUS["H100"], "bf16")
        sp = self.decode(l8, 1, 1, 4, 1, GPUS["H100"], "bf16", ngram)
        self.assertEqual(base.max_slots, sp.max_slots)
        # The profile's low cross-workload acceptance prior is not guaranteed
        # to beat baseline once k-position verification work is charged.
        self.assertNotEqual(sp.tps, base.tps)

    def test_draft_weights_and_draft_kv_shrink_slots(self):
        ds3 = MODELS["g31"]
        mtp = resolve_spec_runtime(ds3, "mtp", 0, 0.0, "fp8")
        base_mem = compute_memory(ds3, 8, 1, GPUS["B200"], 0.90, 2.0, "fp8", self.eff)
        spec_mem = compute_memory(ds3, 8, 1, GPUS["B200"], 0.90, 2.0, "fp8", self.eff, mtp)
        self.assertAlmostEqual(
            spec_mem.weights - base_mem.weights,
            mtp.draft_weight_bytes / 8,
            delta=1.0,
        )

        base = self.decode(ds3, 8, 1, 1, 1, GPUS["B200"], "fp8")
        sp = self.decode(ds3, 8, 1, 1, 1, GPUS["B200"], "fp8", mtp)
        self.assertLess(sp.max_slots, base.max_slots)

    def test_speedup_erodes_as_batch_turns_compute_bound(self):
        l8 = MODELS["l8"]
        eagle = resolve_spec_runtime(l8, "eagle3", 0, 0.0, "bf16")
        low = self.decode(l8, 8, 1, 8, 8, GPUS["H100"], "bf16", eagle)
        high = self.decode(l8, 8, 1, 1024, 8, GPUS["H100"], "bf16", eagle)
        self.assertIsNotNone(low)
        self.assertIsNotNone(high)
        self.assertGreater(low.spec_speedup, 1.5)
        self.assertLess(high.spec_speedup, low.spec_speedup)

    def test_nemotron_dspark_matches_published_acceptance_length(self):
        model = MODELS["nemotron35-lightning"]
        spec = resolve_spec_runtime(model, "dspark", 0, 0.0, "nvfp4")
        self.assertEqual(spec.k, 7)
        self.assertAlmostEqual(spec.tau, 3.75, places=5)

    def test_compute_data_carries_spec_speedup(self):
        l8 = MODELS["l8"]
        eagle = resolve_spec_runtime(l8, "eagle3", 0, 0.0, "bf16")
        base = compute_data(
            l8,
            (1, 1, 1),
            (1, 1, 1),
            4,
            512,
            256,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            0.0,
            self.eff,
            self.eff,
        )
        sp = compute_data(
            l8,
            (1, 1, 1),
            (1, 1, 1),
            4,
            512,
            256,
            GPUS["H100"],
            0.90,
            2.0,
            "bf16",
            0.0,
            self.eff,
            self.eff,
            eagle,
        )
        self.assertGreater(sp.rps, base.rps)
        self.assertGreater(sp.tps, base.tps)

    def test_auto_k_searches_supported_calibrated_depths_at_declared_probe(self):
        base_model = MODELS["l8"]
        profile = replace(
            base_model.spec_profile("eagle3"),
            supported_ks=(1, 3),
            acceptance_alpha_by_k=((1, 0.45), (3, 0.75)),
        )
        model = replace(base_model, speculative_profiles=(profile,))
        selection = optimize_spec_k(
            model,
            "eagle3",
            0.0,
            "bf16",
            1,
            1,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            self.chat_in,
            self.chat_out,
            self.eff,
            probe_concurrency=7,
        )

        self.assertIsNotNone(selection.runtime)
        self.assertIn(selection.selected_k, (1, 3))
        self.assertEqual(selection.probe_concurrency, 7)
        self.assertTrue(selection.runtime.auto_selected)
        self.assertAlmostEqual(
            selection.runtime.alpha,
            dict(profile.acceptance_alpha_by_k)[selection.selected_k],
        )

    def test_auto_k_bounds_search_by_finite_output_length(self):
        selection = optimize_spec_k(
            MODELS["l8"],
            "eagle3",
            0.0,
            "bf16",
            1,
            1,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            self.chat_in,
            [100, 0, 0, 0, 0, 0],
            self.eff,
        )

        self.assertIsNotNone(selection.runtime)
        self.assertLessEqual(selection.selected_k, 31)

    def test_auto_k_reports_when_spec_off_is_better(self):
        selection = optimize_spec_k(
            MODELS["l8"],
            "eagle3",
            0.001,
            "bf16",
            1,
            1,
            1,
            GPUS["H100"],
            0.90,
            2.0,
            self.chat_in,
            self.chat_out,
            self.eff,
        )

        self.assertIsNotNone(selection.runtime)
        self.assertFalse(selection.beneficial)
        self.assertLess(selection.speedup, 1.0)
        self.assertIn("spec off", selection.reason)

    def test_spec_cycle_charges_fixed_runtime_overheads(self):
        model = MODELS["l8"]
        runtime = resolve_spec_runtime(model, "eagle3", 3, 0.7, "bf16")
        args = (model, 1, 1, 1, GPUS["H100"], "bf16", 1024, self.eff)
        charged = _decode_step_time(*args, spec=runtime)
        with (
            patch("engine.inference.decode.SPEC_DRAFT_LAUNCH_OVERHEAD_S", 0.0),
            patch("engine.inference.decode.SPEC_SCHEDULER_OVERHEAD_S", 0.0),
            patch("engine.inference.decode.SPEC_REJECTION_SYNC_OVERHEAD_S", 0.0),
        ):
            without_fixed_cost = _decode_step_time(*args, spec=runtime)

        self.assertGreater(charged, without_fixed_cost)

    def test_user_pareto_selects_supported_depths_independently_at_each_load(self):
        assignment = ModelAssignment(
            2,
            "l8",
            1,
            1,
            1,
            1,
            "bf16",
            spec_method="eagle3",
            spec_k=0,
        )
        state = PlannerState(gpus=[GpuPool(1, "H100", 1)], models=[assignment])
        retune_models(state, preserve_existing=True)
        datasets = chart_user_pareto(state, [1, 4, 32], deployment=resolve_deployment(state))

        self.assertEqual(len(datasets), 1)
        dataset = datasets[0]
        self.assertIn("Auto", dataset["label"])
        self.assertTrue(dataset["spec_auto"])
        self.assertEqual(dataset["spec_k"], 0)
        self.assertEqual([p["spec_probe_concurrency"] for p in dataset["data"]], [1, 4, 32])
        self.assertEqual([p["spec_k"] for p in dataset["data"]], [4, 2, 0])
        for point in dataset["data"]:
            self.assertEqual(point["spec_beneficial"], point["spec_k"] > 0)
            self.assertEqual(point["spec_alpha"] > 0, point["spec_k"] > 0)
            self.assertGreaterEqual(point["spec_speedup"], 1.0)
        self.assertEqual(assignment.spec_k, 0)


if __name__ == "__main__":
    unittest.main()
