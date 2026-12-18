import unittest

import data.models as data_models
from calc import (
    EfficiencyParams,
    compute_embedding,
    compute_embedding_distribution,
    embedding_doc_stats,
    embedding_sequence_length,
    embedding_vectors_per_input,
    kv_bytes_per_token,
    kv_cache_bytes_for_sequence,
    linear_attention_state_bytes,
    resolve_spec_runtime,
    valid_strategies,
)
from data import (
    AA_CLOUD_METRICS,
    AA_MODEL_METRICS,
    AA_MODEL_QUALITY_CONFIDENCE,
    AA_QUALITY_PLACEHOLDER,
    ARCHIVED_MODELS,
    CLOUD_MODELS,
    CLOUD_PRICING_CAPTURED_AT,
    CLOUD_PRICING_SOURCES,
    CORPO_CLOUD_PRESETS,
    EMBEDDING_DECONTAMINATED_BEIR_SOURCES,
    EMBEDDING_DOC_BUCKETS,
    EMBEDDING_DOC_PRESETS,
    EMBEDDING_QUALITY_PLACEHOLDER,
    EMBEDDING_QUALITY_SOURCES,
    GPU_FP4_FLOPS,
    GPU_TDP_WATTS,
    GPUS,
    MODELS,
    OPEN_MODEL_ARCHITECTURE_SOURCES,
    PREVIEW_ASSUMPTIONS,
    PREVIEW_ASSUMPTIONS_CAPTURED_AT,
    PUBLISHED_EMBEDDING_DECONTAMINATED_BEIR,
    PUBLISHED_EMBEDDING_QUALITY,
    aa_intelligence_to_quality,
    aa_output_tokens_to_efficiency,
    cloud_models_missing_quality_anchors,
    get_quantization_profile,
    quality_to_aa_intelligence,
    text_models_missing_quality_anchors,
)
from data.groups import models_by_category, models_by_kind
from data.models_text import (
    DEEPSEEK_V4_FLASH_ARCH_CAPTURED_AT,
    DEEPSEEK_V4_FLASH_ARCH_SOURCES,
    DEEPSEEK_V4_FLASH_TARGET_COMPRESSION_RATIOS,
    GLM53_FLASH_ARCH_CAPTURED_AT,
    GLM53_FLASH_ARCH_SOURCES,
    GLM53_FLASH_BASE_FP8_WEIGHT_BYTES,
    GLM53_FLASH_MTP_ACTIVE_PARAMS,
    GLM53_FLASH_MTP_FP8_WEIGHT_BYTES,
    GLM53_FLASH_MTP_RESIDENT_PARAMS,
)


class ModelCatalogTests(unittest.TestCase):
    def test_picker_retirement_preserves_saved_model_keys_and_visible_successors(self):
        retired = {
            "lfm2-700m",
            "lfm2-24b-a2b",
            "glm45",
            "glm46",
            "mimo-v2.5",
            "mimo-v2.5-pro",
            "pplx-embed-v1-late-0.6b",
            "lfm3-1.7b-base",
        } | {key for key in MODELS if key.startswith("rwkv")}
        category_keys = {m.key for group in models_by_category().values() for m in group}
        picker_keys = {
            m.key
            for categories in models_by_kind().values()
            for group in categories.values()
            for m in group
        }
        for key in retired:
            with self.subTest(retired=key):
                self.assertIn(key, MODELS)
                self.assertTrue(MODELS[key].hidden)
                self.assertNotIn(key, category_keys)
                self.assertNotIn(key, picker_keys)
        for key in (
            "mi7",
            "mx87",
            "cs22",
            "ms32",
            "mm31",
            "lfm2.5-24b-a2b",
            "lfm3-1.7b",
            "glm47",
            "mimo-v2.6-flash-rl",
            "mimo-v2.6-pro-rl",
            "pplx-embed-v2-late-0.6b",
        ):
            with self.subTest(visible=key):
                self.assertIn(key, picker_keys)
        self.assertEqual(MODELS["ms32"].quality_confidence, 0.0)
        self.assertIn("ms32", AA_QUALITY_PLACEHOLDER)

    def test_archived_releases_are_outside_live_catalog_and_have_recovery_metadata(self):
        self.assertTrue(set(ARCHIVED_MODELS).isdisjoint(MODELS))
        for key, archived in ARCHIVED_MODELS.items():
            with self.subTest(model=key):
                self.assertIn(archived.replaced_by, MODELS)
                self.assertTrue(archived.source.startswith("https://"))
                self.assertRegex(archived.source_revision, r"^[0-9a-f]{40}$")

    def test_audited_open_models_have_pinned_primary_sources(self):
        for key, source in OPEN_MODEL_ARCHITECTURE_SOURCES.items():
            with self.subTest(model=key):
                self.assertIn(key, MODELS)
                self.assertTrue(
                    source.repository.startswith(
                        (
                            "https://huggingface.co/",
                            "https://github.com/facebookresearch/omnilingual-asr",
                        )
                    )
                )
                self.assertRegex(source.revision, r"^[0-9a-f]{40}$")
                self.assertIn(source.revision, source.config_url)

    def test_every_model_has_pinned_sources_or_an_explicit_unpublished_reason(self):
        from data.model_sources import UNPUBLISHED_MODEL_ARCHITECTURE_SOURCES

        self.assertEqual(
            MODELS.keys() - OPEN_MODEL_ARCHITECTURE_SOURCES.keys(),
            UNPUBLISHED_MODEL_ARCHITECTURE_SOURCES.keys(),
        )
        for source in UNPUBLISHED_MODEL_ARCHITECTURE_SOURCES.values():
            self.assertIsNone(source["revision"])
            self.assertTrue(source["repository"].startswith("https://docs."))
            self.assertIn("proxy", source["note"].replace("proxies", "proxy"))

    def test_aa_quality_transform_round_trips_and_does_not_flatten_catalog_scores(self):
        for score in (7.0, 32.0, 51.0, 54.0, 60.0):
            with self.subTest(score=score):
                self.assertAlmostEqual(
                    quality_to_aa_intelligence(aa_intelligence_to_quality(score)), score
                )

        # A 54-point anchor exists in the catalog and must remain distinguishable
        # from the former 51-point ceiling.
        self.assertGreater(
            MODELS["mimo-v2.5-pro"].quality,
            aa_intelligence_to_quality(51.0),
        )

    def test_cloud_pricing_snapshot_uses_current_september_2026_families(self):
        expected = {
            "gpt-6-astra": ("GPT-6 Astra", 10.00, 1.00, 50.00),
            "gpt-5.6-terra": ("GPT-5.6 Terra", 2.00, 0.20, 12.00),
            "gpt-5.6-luna": ("GPT-5.6 Luna", 0.20, 0.02, 1.20),
            "claude-fable": ("Claude Fable 5.1", 10.00, 0.25, 50.00),
            "claude-opus": ("Claude Opus 5", 5.00, 0.50, 25.00),
            "claude-sonnet": ("Claude Sonnet 5", 2.00, 0.20, 10.00),
            "claude-haiku": ("Claude Haiku 4.5", 1.00, 0.10, 5.00),
            "gemini-pro": ("Gemini 3.1 Pro Preview", 2.00, 0.20, 12.00),
            "gemini-flash": ("Gemini 3.6 Flash", 0.75, 0.075, 3.75),
            "gemini-3.7-flash": ("Gemini 3.7 Flash", 0.75, 0.075, 3.75),
            "gemini-3.8-flash": ("Gemini 3.8 Flash", 0.75, 0.075, 3.75),
            "gemini-flash-lite": ("Gemini 3.5 Flash-Lite", 0.30, 0.03, 2.50),
            "mistral-medium": ("Mistral Medium 3.5", 1.50, 0.15, 7.50),
            "mistral-large": ("Mistral Large 3", 0.50, 0.05, 1.50),
            "mistral-small": ("Mistral Small 4", 0.15, 0.15, 0.60),
            "codestral-2501": ("Codestral", 0.30, 0.03, 0.90),
            "grok-4.6": ("Grok 4.6", 2.00, 0.50, 6.00),
            "deepseek-v4-flash": ("DeepSeek V4.1 Flash 1214", 0.18125, 0.003625, 0.725),
            "deepseek-v4-pro": ("DeepSeek V4 Pro 0813", 0.7975, 0.026583333333333334, 2.3925),
        }

        self.assertEqual(CLOUD_PRICING_CAPTURED_AT, "2026-09-21")
        for key, (label, price_in, cached_in, price_out) in expected.items():
            with self.subTest(key=key):
                cloud = CLOUD_MODELS[key]
                self.assertEqual(cloud["label"], label)
                self.assertEqual(cloud["in_per_m"], price_in)
                self.assertEqual(cloud["cached_in_per_m"], cached_in)
                self.assertEqual(cloud["out_per_m"], price_out)
                self.assertIn(cloud["vendor"], CLOUD_PRICING_SOURCES)
                self.assertEqual(cloud["pricing_captured_at"], CLOUD_PRICING_CAPTURED_AT)
                self.assertEqual(cloud["pricing_source"], CLOUD_PRICING_SOURCES[cloud["vendor"]])

        for key, cloud in CLOUD_MODELS.items():
            if cloud.get("pricing_captured_at") in {
                "2026-11-11",
                "2026-11-22",
                "2026-11-25",
                "2026-12-06",
                "2026-12-17",
            }:
                self.assertTrue(cloud["pricing_source"].startswith("https://"))
                continue
            if key.startswith("kimi") or key in {
                "claude-opus-5.5",
                "claude-sonnet-5.5",
                "claude-haiku-5.5",
                "mistral-large-4",
            }:
                continue
            with self.subTest(provenance=key):
                self.assertEqual(cloud["pricing_captured_at"], CLOUD_PRICING_CAPTURED_AT)
                self.assertTrue(cloud["pricing_source"].startswith("https://"))

        self.assertTrue(CLOUD_MODELS["mistral-large-2"]["legacy"])
        self.assertNotIn("price_note", CLOUD_MODELS["claude-sonnet"])
        self.assertIn("<=200k", CLOUD_MODELS["gemini-pro"]["price_note"])

    def test_cloud_context_tiers_and_current_api_ids_are_explicit(self):
        expected_openai_long_context = {
            "gpt-6-astra": (20.00, 2.00, 75.00),
            "gpt-5.6-sol": (10.00, 1.00, 45.00),
            "gpt-5.6-terra": (4.00, 0.40, 18.00),
            "gpt-5.6-luna": (0.40, 0.04, 1.80),
        }
        for key, (price_in, cached_in, price_out) in expected_openai_long_context.items():
            with self.subTest(key=key):
                cloud = CLOUD_MODELS[key]
                self.assertEqual(cloud["long_context_threshold_tokens"], 272_000)
                self.assertEqual(cloud["long_context_in_per_m"], price_in)
                self.assertEqual(cloud["long_context_cached_in_per_m"], cached_in)
                self.assertEqual(cloud["long_context_out_per_m"], price_out)

        gemini_pro = CLOUD_MODELS["gemini-pro"]
        self.assertEqual(gemini_pro["long_context_threshold_tokens"], 200_000)
        self.assertEqual(gemini_pro["long_context_in_per_m"], 4.00)
        self.assertEqual(gemini_pro["long_context_cached_in_per_m"], 0.40)
        self.assertEqual(gemini_pro["long_context_out_per_m"], 18.00)

        gemini_flash = CLOUD_MODELS["gemini-flash"]
        self.assertEqual(gemini_flash["api_model"], "gemini-3.6-flash")
        self.assertEqual(gemini_flash["max_context_tokens"], 1_048_576)
        self.assertEqual(CLOUD_MODELS["gemini-flash-lite"]["max_context_tokens"], 1_048_576)
        self.assertEqual(CLOUD_MODELS["claude-opus"]["api_model"], "claude-opus-5")
        self.assertEqual(CLOUD_MODELS["claude-fable"]["api_model"], "claude-fable-5-1")
        self.assertEqual(CLOUD_MODELS["grok-4.6"]["api_model"], "grok-4.6")
        self.assertEqual(CLOUD_MODELS["kimi-k3"]["api_model"], "kimi-k3")
        self.assertEqual(CLOUD_MODELS["command-a-03-2025"]["api_model"], "command-a-03-2025")
        self.assertEqual(CLOUD_MODELS["command-r7b-12-2024"]["api_model"], "command-r7b-12-2024")

    def test_cloud_procurement_presets_have_no_dangling_or_legacy_keys(self):
        for name, preset in CORPO_CLOUD_PRESETS.items():
            with self.subTest(preset=name):
                self.assertTrue(set(preset["models"]) <= set(CLOUD_MODELS))
                self.assertFalse(any(CLOUD_MODELS[key].get("legacy") for key in preset["models"]))

        self.assertIn("mistral-small", CORPO_CLOUD_PRESETS["current"]["models"])
        self.assertNotIn("mistral-large-2", CORPO_CLOUD_PRESETS["current"]["models"])

    def test_preview_entries_have_dated_assumption_records(self):
        visible_preview_models = {
            f"model:{key}"
            for key, model in MODELS.items()
            if not model.hidden
            and not key.startswith("kimi")
            and ("preview" in key.lower() or "preview" in model.name.lower())
        }
        preview_cloud_models = {
            f"cloud:{key}"
            for key, model in CLOUD_MODELS.items()
            if not key.startswith("kimi") and "preview" in str(model["label"]).lower()
        }

        self.assertTrue(visible_preview_models <= set(PREVIEW_ASSUMPTIONS))
        self.assertTrue(preview_cloud_models <= set(PREVIEW_ASSUMPTIONS))
        self.assertEqual(PREVIEW_ASSUMPTIONS_CAPTURED_AT, "2026-09-21")
        for key, record in PREVIEW_ASSUMPTIONS.items():
            with self.subTest(key=key):
                self.assertNotIn("kimi", key)
                self.assertEqual(
                    record["captured_at"],
                    "2026-12-17"
                    if key.split(":")[-1] in {"mistral-5-flash", "mistral-5-nano"}
                    else "2026-12-09"
                    if key in {"gpu:RUBIN_NVL72", "gpu:CrescentIsland"}
                    else "2026-11-11"
                    if key == "gpu:TT_GALAXY_BLACKHOLE"
                    else "2026-11-25"
                    if key in {"gpu:MI455X", "gpu:HELIOS_MI455X", "gpu:HELIOS_MI450X"}
                    else "2026-12-06"
                    if key == "gpu:MAC_STUDIO_M5_ULTRA"
                    else PREVIEW_ASSUMPTIONS_CAPTURED_AT,
                )
                self.assertTrue(str(record["source"]).startswith("https://"))
                self.assertTrue(record["status"])
                self.assertTrue(record["assumptions"])

    def test_kimi_k3_open_release_uses_exact_reported_architecture(self):
        self.assertNotIn("kimi-k3-preview", MODELS)
        model = MODELS["kimi-k3"]

        self.assertEqual(model.name, "Kimi K3 2.78T-A104.2B")
        self.assertEqual(model.cat, "Kimi")
        self.assertEqual(model.total_params, 2.78e12)
        self.assertEqual(model.active_params, 104.2e9)
        self.assertTrue(model.is_moe)
        self.assertEqual(model.layers, 93)
        self.assertEqual(model.hidden_size, 7168)
        self.assertEqual(model.num_heads, 96)
        self.assertEqual(model.kv_heads, 96)
        self.assertEqual(model.max_context_tokens, 1_048_576)
        self.assertEqual(model.linear_attention_layer_count, 69)
        self.assertEqual(model.attention_layer_count, 24)
        self.assertEqual(model.kv_layer_count, 24)
        self.assertEqual(model.mla_kv_dim, 512)
        self.assertEqual(model.mla_rope_dim, 64)
        self.assertEqual(model.attention_residual_block_size, 12)
        self.assertEqual(model.attention_residual_block_count, 8)
        self.assertEqual(model.attention_residual_source_count, 9)
        self.assertEqual(model.moe_latent_dim, 3584)
        self.assertEqual(model.moe_intermediate_dim, 3072)
        self.assertEqual(model.moe_routed_experts, 896)
        self.assertEqual(model.moe_active_experts, 16)
        self.assertEqual(model.moe_shared_experts, 2)
        self.assertEqual(model.activation_label, "SiTU-GLU β1=4 β2=25")
        self.assertIn("lower-bounded/full-rank KDA", model.attention_label)
        self.assertIn("NoPE Gated MLA", model.attention_label)
        self.assertIn("Block AttnRes 12-layer/8 blocks", model.attention_label)
        self.assertIn("Stable LatentMoE 16/896 + 2 shared", model.attention_label)
        self.assertNotIn("proxy", model.attention_label.lower())
        self.assertTrue({"tools", "ctx_128k", "images", "reasoning"} <= model.capabilities)
        self.assertNotIn("audio", model.capabilities)
        self.assertAlmostEqual(model.quality, aa_intelligence_to_quality(57.0))
        self.assertAlmostEqual(model.token_efficiency, aa_output_tokens_to_efficiency(130.0))
        self.assertAlmostEqual(model.quality_confidence, 1.0)

    def test_kimi_k3_native_mxfp4_profile_uses_exact_release_artifact(self):
        model = MODELS["kimi-k3"]
        profile = get_quantization_profile("kimi-k3", "mxfp4")

        self.assertIsNotNone(profile)
        self.assertEqual(profile.source_repo, "moonshotai/Kimi-K3")
        self.assertEqual(profile.source_revision, "9f62e4e9fffbd0a83ddd60e1c209d828994b3569")
        self.assertEqual(profile.captured_at, "2026-07-27")
        self.assertEqual(profile.source_kind, "exact")
        self.assertEqual(profile.total_weight_bytes, 1_560_860_324_864)
        self.assertAlmostEqual(model.weight_bytes_per_param("mxfp4"), 0.5614605485122303)
        self.assertAlmostEqual(
            model.active_weight_bytes("mxfp4") / model.active_params, 1.313609348872837
        )
        self.assertAlmostEqual(profile.compute_precision_shares["mxfp4"], 0.466606256890595)
        self.assertIn("latent MoE projections, shared experts, and routers BF16", profile.retained)

    def test_kimi_k3_exposes_published_dspark_speculator(self):
        dspark = next(p for p in MODELS["kimi-k3"].speculative_profiles if p.method == "dspark")

        self.assertTrue(dspark.parallel_draft)
        self.assertEqual(dspark.default_k, 7)
        self.assertIn(7, dspark.supported_ks)
        self.assertIn("Kimi-K3-DSpark", dspark.source)
        self.assertEqual(dspark.exact_weight_bytes, 7_124_625_922)
        self.assertAlmostEqual(sum(dspark.acceptance_alpha**j for j in range(8)), 3.85)

    def test_kimi_k3_cloud_api_pricing_and_procurement_preset(self):
        cloud = CLOUD_MODELS["kimi-k3"]
        preset = CORPO_CLOUD_PRESETS["with_kimi"]

        self.assertEqual(cloud["vendor"], "Moonshot AI")
        self.assertEqual(cloud["in_per_m"], 3.00)
        self.assertEqual(cloud["cached_in_per_m"], 0.30)
        self.assertEqual(cloud["out_per_m"], 15.00)
        self.assertEqual(cloud["max_context_tokens"], 1_048_576)
        self.assertTrue({"tools", "ctx_128k", "images", "reasoning"} <= set(cloud["capabilities"]))
        self.assertAlmostEqual(cloud["quality"], aa_intelligence_to_quality(57.0))
        self.assertAlmostEqual(cloud["token_efficiency"], aa_output_tokens_to_efficiency(130.0))
        self.assertIn("kimi-k3", preset["models"])

    def test_inkling_family_captures_released_geometry(self):
        model = MODELS["inkling"]
        small = MODELS["inkling-small-preview"]

        self.assertEqual(model.name, "Inkling 975B-A41B")
        self.assertEqual(model.cat, "Thinking Machines")
        self.assertEqual(model.total_params, 952_377_623_626)
        self.assertEqual(model.active_params, 41e9)
        self.assertEqual(model.layers, 66)
        self.assertEqual(model.hidden_size, 6144)
        self.assertEqual(model.num_heads, 64)
        self.assertEqual(model.kv_heads, 16)
        self.assertEqual(model.global_kv_heads, 8)
        self.assertEqual(model.local_attention_layers, 55)
        self.assertEqual(model.local_attention_window, 512)
        self.assertEqual(model.max_context_tokens, 1_048_576)
        self.assertTrue({"tools", "ctx_128k", "images", "audio", "reasoning"} <= model.capabilities)
        expected_kv_bytes = ((55 * 2 * 16 * 128) + (11 * 2 * 8 * 128)) * 2
        self.assertEqual(kv_bytes_per_token(model, "bf16"), expected_kv_bytes)

        profile = get_quantization_profile("inkling", "nvfp4")
        self.assertIsNotNone(profile)
        self.assertEqual(profile.source_repo, "thinkingmachines/Inkling-NVFP4")
        self.assertEqual(profile.source_kind, "exact")
        self.assertAlmostEqual(model.weight_gb("nvfp4"), 592.005, places=3)

        self.assertEqual(small.name, "Inkling-Small 276B-A12B")
        self.assertEqual(small.total_params, 265_956_439_090)
        self.assertEqual(small.active_params, 12e9)
        self.assertEqual(small.layers, 42)
        self.assertEqual(small.local_attention_layers, 35)
        self.assertEqual(small.global_kv_heads, 8)
        self.assertEqual(small.max_context_tokens, 1_048_576)
        self.assertIn("35 SWA 512 + 7 global", small.attention_label)
        self.assertTrue({"tools", "ctx_128k", "images", "audio", "reasoning"} <= small.capabilities)
        self.assertAlmostEqual(small.quality_confidence, 0.65)

    def test_command_a_plus_catalog_entry_matches_public_specs(self):
        model = MODELS["command-a-plus-05-2026"]

        self.assertEqual(model.name, "Command A+ 05-2026")
        self.assertEqual(model.cat, "Cohere")
        self.assertEqual(model.size_label, "219B-A25B")
        self.assertTrue(model.is_moe)
        self.assertEqual(model.layers, 32)
        self.assertEqual(model.num_heads, 128)
        self.assertEqual(model.kv_heads, 8)
        self.assertEqual(model.head_dim, 128)
        self.assertEqual(model.hidden_size, 4096)
        self.assertEqual(model.local_attention_layers, 24)
        self.assertEqual(model.local_attention_window, 4096)
        self.assertTrue({"tools", "ctx_128k", "images", "reasoning"} <= model.capabilities)
        self.assertAlmostEqual(model.quality, aa_intelligence_to_quality(37.0))
        self.assertAlmostEqual(model.token_efficiency, aa_output_tokens_to_efficiency(66.0))

    def test_command_a_plus_w4a4_min_hardware_shapes_fit(self):
        model = MODELS["command-a-plus-05-2026"]

        self.assertTrue(valid_strategies(model, 1, GPUS["B200"], 0.90, 4.0, "nvfp4"))
        self.assertTrue(valid_strategies(model, 2, GPUS["H100"], 0.90, 4.0, "nvfp4"))

    def test_recent_cohere_llm_entries_use_published_size_and_proxy_configs(self):
        command_r7b = MODELS["command-r7b-12-2024"]
        north = MODELS["north-mini-code-1-0"]
        tiny_models = {
            "tiny-aya-global": "Tiny Aya Global 3.35B",
            "tiny-aya-earth": "Tiny Aya Earth 3.35B",
            "tiny-aya-fire": "Tiny Aya Fire 3.35B",
            "tiny-aya-water": "Tiny Aya Water 3.35B",
        }

        self.assertNotIn("command-a-03-2025", MODELS)
        self.assertEqual(
            ARCHIVED_MODELS["command-a-03-2025"].replaced_by,
            "command-a-plus-05-2026",
        )

        self.assertEqual(command_r7b.size_label, "8B")
        self.assertEqual(command_r7b.total_params, 8_028_033_024)
        self.assertTrue({"tools", "ctx_128k"} <= command_r7b.capabilities)
        self.assertIn("proxy", command_r7b.attention_label)
        self.assertAlmostEqual(command_r7b.quality_confidence, 0.60)

        self.assertEqual(north.name, "North Mini Code 1.0 30B-A3B")
        self.assertEqual(north.size_label, "30B-A3B")
        self.assertTrue(north.is_moe)
        self.assertEqual(north.total_params, 30_484_303_872)
        self.assertEqual(north.active_params, 3e9)
        self.assertTrue({"tools", "ctx_128k"} <= north.capabilities)
        self.assertEqual(north.layers, 49)
        self.assertEqual(north.num_heads, 32)
        self.assertEqual(north.local_attention_layers, 36)
        self.assertEqual(north.local_attention_window, 4096)
        self.assertAlmostEqual(north.quality, aa_intelligence_to_quality(37.0))
        self.assertAlmostEqual(north.quality_confidence, 0.45)

        for key, name in tiny_models.items():
            with self.subTest(key=key):
                tiny = MODELS[key]

                self.assertEqual(tiny.name, name)
                self.assertEqual(tiny.size_label, "3.3B")
                self.assertEqual(tiny.total_params, 3_349_227_520)
                self.assertFalse(tiny.is_moe)
                self.assertEqual(tiny.capabilities, frozenset())
                self.assertEqual(tiny.local_attention_layers, 24)
                self.assertEqual(tiny.local_attention_window, 4096)
                self.assertIn("Tiny Aya gated-config proxy", tiny.attention_label)
                self.assertAlmostEqual(tiny.quality_confidence, 0.45)

    def test_recent_cohere_cloud_models_are_priced_and_selectable(self):
        command_a = CLOUD_MODELS["command-a-03-2025"]
        command_r7b = CLOUD_MODELS["command-r7b-12-2024"]
        cohere_preset = CORPO_CLOUD_PRESETS["with_cohere"]["models"]

        self.assertEqual(command_a["vendor"], "Cohere")
        self.assertEqual(command_a["in_per_m"], 2.50)
        self.assertEqual(command_a["out_per_m"], 10.00)
        self.assertEqual(command_r7b["vendor"], "Cohere")
        self.assertEqual(command_r7b["in_per_m"], 0.0375)
        self.assertEqual(command_r7b["out_per_m"], 0.15)
        self.assertIn("command-a-03-2025", cohere_preset)
        self.assertIn("command-r7b-12-2024", cohere_preset)

    def test_deepseek_v4_flash_0731_uses_official_config_and_dspark(self):
        model = MODELS["deepseek-v4-flash"]

        self.assertIn("0731", model.name)
        self.assertEqual(model.total_params, 284e9)
        self.assertEqual(model.active_params, 13e9)
        self.assertTrue(model.is_moe)
        self.assertEqual(model.layers, 43)
        self.assertEqual(model.hidden_size, 4096)
        self.assertEqual(model.num_heads, 64)
        self.assertEqual(model.kv_heads, 1)
        self.assertEqual(model.head_dim, 512)
        self.assertEqual(model.max_context_tokens, 1_048_576)
        self.assertEqual(model.mla_kv_dim, 512)
        self.assertEqual(model.mla_rope_dim, 64)
        self.assertTrue(model.mla_tp_supported)
        self.assertEqual(model.sparse_attention_top_k, 512)
        self.assertEqual(model.sparse_indexer_heads, 64)
        self.assertEqual(model.sparse_indexer_head_dim, 128)
        self.assertEqual(model.sparse_indexer_layers, 21)
        self.assertEqual(
            model.attention_compression_ratios,
            DEEPSEEK_V4_FLASH_TARGET_COMPRESSION_RATIOS,
        )
        self.assertEqual(len(model.attention_compression_ratios), model.layers)
        self.assertEqual(model.attention_compression_ratios.count(0), 2)
        self.assertEqual(model.attention_compression_ratios.count(4), 21)
        self.assertEqual(model.attention_compression_ratios.count(128), 20)
        self.assertEqual(model.attention_compression_ratios[-2:], (128, 4))
        self.assertEqual(model.compressed_attention_window, 128)
        self.assertEqual(model.compressed_attention_indexer_ratio, 4)
        self.assertEqual(model.sparse_indexer_cache_bytes_per_token, 132.0)
        self.assertEqual(model.moe_intermediate_dim, 2048)
        self.assertEqual(model.moe_routed_experts, 256)
        self.assertEqual(model.moe_active_experts, 6)
        self.assertEqual(model.moe_shared_experts, 1)
        self.assertNotIn("preview", model.name.lower())

        dspark = next(p for p in model.speculative_profiles if p.method == "dspark")
        self.assertTrue(dspark.parallel_draft)
        self.assertEqual(dspark.default_k, 7)
        self.assertIn(7, dspark.supported_ks)
        self.assertIn("DeepSeek-V4-Flash-0731", dspark.source)
        self.assertEqual(DEEPSEEK_V4_FLASH_ARCH_CAPTURED_AT, "2026-12-18")
        self.assertTrue(
            all(source.startswith("https://") for source in DEEPSEEK_V4_FLASH_ARCH_SOURCES)
        )

    def test_deepseek_v4_pro_uses_released_0813_architecture(self):
        model = MODELS["deepseek-v4-pro"]
        self.assertNotIn("preview", model.name.lower())
        self.assertEqual((model.layers, model.hidden_size), (61, 7168))
        self.assertEqual((model.num_heads, model.kv_heads, model.head_dim), (128, 1, 512))
        self.assertEqual((model.moe_routed_experts, model.moe_active_experts), (384, 6))
        self.assertEqual(len(model.attention_compression_ratios), 61)
        self.assertEqual(model.native_precision_key, "mxfp4")
        self.assertNotIn("preview", CLOUD_MODELS["deepseek-v4-pro"]["label"].lower())
        self.assertNotIn("cloud:deepseek-v4-pro", PREVIEW_ASSUMPTIONS)

    def test_laguna_m1_catalog_entry_uses_public_poolside_specs(self):
        model = MODELS["laguna-m1"]

        self.assertEqual(model.name, "Laguna M.1 225B-A23B")
        self.assertEqual(model.cat, "Poolside")
        self.assertEqual(model.size_label, "226B-A23B")
        self.assertTrue(model.is_moe)
        self.assertEqual(model.total_params, 225_795_725_568)
        self.assertEqual(model.active_params, 23e9)
        self.assertEqual(model.layers, 70)
        self.assertEqual(model.num_heads, 64)
        self.assertEqual(model.kv_heads, 8)
        self.assertEqual(model.head_dim, 128)
        self.assertEqual(model.hidden_size, 4096)
        self.assertEqual(model.local_attention_layers, 0)
        self.assertEqual(model.max_context_tokens, 262144)
        self.assertNotIn("proxy", model.attention_label)
        self.assertTrue({"tools", "ctx_128k", "reasoning"} <= model.capabilities)
        self.assertNotIn("images", model.capabilities)
        self.assertAlmostEqual(model.quality, aa_intelligence_to_quality(44.0))
        self.assertAlmostEqual(model.token_efficiency, aa_output_tokens_to_efficiency(95.0))
        self.assertAlmostEqual(model.quality_confidence, 0.55)

    def test_laguna_xs_21_catalog_entry_uses_public_poolside_specs(self):
        model = MODELS["laguna-xs-2-1"]

        self.assertEqual(model.name, "Laguna XS 2.1 33B-A3B")
        self.assertEqual(model.cat, "Poolside")
        self.assertEqual(model.size_label, "33B-A3B")
        self.assertTrue(model.is_moe)
        self.assertEqual(model.total_params, 33_442_617_088)
        self.assertEqual(model.active_params, 3e9)
        self.assertEqual(model.max_context_tokens, 256 * 1024)
        self.assertEqual(model.layers, 40)
        self.assertEqual(model.hidden_size, 2048)
        self.assertEqual(model.local_attention_layers, 30)
        self.assertEqual(model.local_attention_window, 512)
        self.assertIn("proxy", model.attention_label)
        self.assertTrue({"tools", "ctx_128k", "reasoning"} <= model.capabilities)
        self.assertNotIn("images", model.capabilities)
        self.assertAlmostEqual(model.quality, aa_intelligence_to_quality(37.0))
        self.assertAlmostEqual(model.token_efficiency, aa_output_tokens_to_efficiency(100.0))
        self.assertAlmostEqual(model.quality_confidence, 0.45)

    def test_laguna_s_21_catalog_entry_uses_public_poolside_specs(self):
        model = MODELS["laguna-s-2-1"]

        self.assertEqual(model.name, "Laguna S 2.1 118B-A8B")
        self.assertEqual(model.cat, "Poolside")
        self.assertEqual(model.size_label, "118B-A8B")
        self.assertTrue(model.is_moe)
        self.assertEqual(model.total_params, 117_561_977_600)
        self.assertEqual(model.active_params, 8e9)
        self.assertEqual(model.max_context_tokens, 1024 * 1024)
        self.assertEqual(model.layers, 48)
        self.assertEqual(model.num_heads, 48)
        self.assertEqual(model.kv_heads, 8)
        self.assertEqual(model.head_dim, 128)
        self.assertEqual(model.hidden_size, 3072)
        self.assertEqual(model.local_attention_layers, 36)
        self.assertEqual(model.local_attention_window, 512)
        self.assertEqual(model.local_attention_heads, 72)
        self.assertNotIn("proxy", model.attention_label)
        self.assertTrue({"tools", "ctx_128k", "reasoning"} <= model.capabilities)
        self.assertNotIn("images", model.capabilities)
        self.assertAlmostEqual(model.quality, aa_intelligence_to_quality(45.0))
        self.assertAlmostEqual(model.token_efficiency, 1.0)
        self.assertAlmostEqual(model.quality_confidence, 0.5)

    def test_latest_only_archive_removes_superseded_glm_rows(self):
        for key in ("glm5", "glm51", "glm52"):
            self.assertNotIn(key, MODELS)
            self.assertEqual(ARCHIVED_MODELS[key].replaced_by, "glm53")
            self.assertTrue(ARCHIVED_MODELS[key].automatic_migration)

    def test_glm53_catalog_entry_uses_official_long_context_config(self):
        model = MODELS["glm53"]

        self.assertEqual(model.name, "GLM-5.3 744B-A40B")
        self.assertEqual(model.total_params, 743_377_019_904)
        self.assertEqual(model.active_params, 40_298_947_584)
        self.assertEqual(model.layers, 78)
        self.assertEqual(model.hidden_size, 6144)
        self.assertEqual(model.num_heads, 64)
        self.assertEqual(model.kv_heads, 64)
        self.assertEqual(model.head_dim, 256)
        self.assertEqual(model.max_context_tokens, 1024 * 1024)
        self.assertTrue(model.is_mla)
        self.assertEqual(model.mla_kv_dim, 512)
        self.assertEqual(model.mla_rope_dim, 64)
        self.assertEqual(model.sparse_attention_top_k, 2048)
        self.assertEqual(model.sparse_indexer_heads, 32)
        self.assertEqual(model.sparse_indexer_head_dim, 128)
        self.assertEqual(model.sparse_indexer_layers, 21)
        self.assertIn("IndexShare", model.attention_label)
        self.assertTrue({"tools", "ctx_128k", "reasoning"} <= model.capabilities)
        self.assertEqual(model.native_precision_key, "fp8")

    def test_glm53_flash_catalog_entry_uses_official_hybrid_config(self):
        model = MODELS["glm53f"]

        self.assertEqual(model.name, "GLM-5.3-Flash 320B-A18B")
        self.assertEqual(model.total_params, 320e9)
        self.assertEqual(model.active_params, 18e9)
        self.assertEqual(model.layers, 45)
        self.assertEqual(model.hidden_size, 4096)
        self.assertEqual(model.num_heads, 64)
        self.assertEqual(model.head_dim, 256)
        self.assertEqual(model.attention_layer_count, 11)
        self.assertEqual(model.kv_layer_count, 11)
        self.assertEqual(model.linear_attention_layer_count, 34)
        self.assertEqual(model.linear_attention_head_count, 64)
        self.assertEqual(model.linear_attention_head_size, 128)
        self.assertEqual(model.linear_attention_k_head_count, 64)
        self.assertEqual(model.linear_attention_kernel_size, 4)
        self.assertTrue(model.is_mla)
        self.assertEqual(model.mla_kv_dim, 512)
        self.assertEqual(model.mla_rope_dim, 0)
        self.assertEqual(model.sparse_attention_top_k, 2048)
        self.assertEqual(model.sparse_indexer_layers, 11)
        self.assertEqual(model.sparse_indexer_compression_ratio, 4)
        self.assertEqual(model.sparse_indexer_cache_elements_per_compressed_token, 128)
        self.assertEqual(model.sparse_indexer_cache_bytes_per_token, 132)
        self.assertEqual(model.max_context_tokens, 1024 * 1024)
        self.assertEqual(model.moe_routed_experts, 288)
        self.assertEqual(model.moe_active_experts, 8)
        self.assertEqual(model.moe_shared_experts, 1)
        self.assertEqual(model.weight_bytes("fp8"), GLM53_FLASH_BASE_FP8_WEIGHT_BYTES)
        self.assertAlmostEqual(model.token_efficiency, aa_output_tokens_to_efficiency(150.0))
        self.assertTrue({"tools", "ctx_128k", "images", "reasoning"} <= model.capabilities)
        self.assertIn("IndexPool", model.attention_label)
        self.assertEqual(GLM53_FLASH_ARCH_CAPTURED_AT, "2026-08-26")
        self.assertTrue(all(source.startswith("https://") for source in GLM53_FLASH_ARCH_SOURCES))

        self.assertEqual(
            {p.method for p in model.speculative_profiles}, {"mtp", "dspark", "dflash2"}
        )
        profile = model.spec_profile("mtp")
        self.assertIsNotNone(profile)
        self.assertEqual(profile.supported_ks, (1,))
        self.assertEqual(profile.draft_params, GLM53_FLASH_MTP_RESIDENT_PARAMS)
        self.assertEqual(profile.active_params, GLM53_FLASH_MTP_ACTIVE_PARAMS)
        self.assertIn("not a benchmark", profile.note)

        runtime = resolve_spec_runtime(model, "mtp", 1, 0.0, "fp8")
        self.assertIsNotNone(runtime)
        assert runtime is not None
        self.assertEqual(runtime.k, 1)
        self.assertEqual(runtime.additional_weight_bytes, GLM53_FLASH_MTP_FP8_WEIGHT_BYTES)
        self.assertAlmostEqual(
            runtime.draft_weight_bytes / runtime.additional_weight_bytes,
            GLM53_FLASH_MTP_ACTIVE_PARAMS / GLM53_FLASH_MTP_RESIDENT_PARAMS,
        )

    def test_audited_hybrid_and_long_context_entries_use_published_geometry(self):
        q397 = MODELS["qwen38-2.4t-a95b"]
        self.assertEqual(
            (q397.layers, q397.hidden_size, q397.attention_layer_count), (92, 8192, 23)
        )
        self.assertEqual(
            (q397.linear_attention_layer_count, q397.linear_attention_head_count), (69, 128)
        )
        self.assertEqual(q397.max_context_tokens, 262144)

        gemma = MODELS["g26"]
        self.assertEqual((gemma.layers, gemma.hidden_size), (30, 2816))
        self.assertEqual((gemma.local_attention_layers, gemma.local_attention_window), (25, 1024))
        self.assertEqual((gemma.local_kv_heads, gemma.global_kv_heads), (8, 2))

        mimo = MODELS["mimo-v2.5"]
        self.assertEqual((mimo.layers, mimo.hidden_size), (48, 4096))
        self.assertEqual((mimo.local_attention_layers, mimo.local_attention_window), (39, 128))
        self.assertEqual((mimo.local_kv_heads, mimo.global_kv_heads), (8, 4))
        self.assertEqual(mimo.max_context_tokens, 1024 * 1024)

        self.assertEqual(MODELS["laguna-m1"].layers, 70)
        self.assertEqual(MODELS["denseon"].embedding_profile.max_sequence_length, 512)

    def test_gemma4_12b_unified_catalog_entry_uses_encoder_free_specs(self):
        model = MODELS["g12"]

        self.assertEqual(model.name, "Gemma 4 12B Unified")
        self.assertEqual(model.cat, "Gemma")
        self.assertEqual(model.size_label, "12B")
        self.assertFalse(model.is_moe)
        self.assertEqual(model.total_params, 11_959_730_224)
        self.assertEqual(model.active_params, 11_907_350_320)
        self.assertEqual(model.layers, 48)
        self.assertEqual(model.attention_layer_count, 48)
        self.assertEqual(model.local_attention_layers, 40)
        self.assertEqual(model.local_attention_window, 1024)
        self.assertEqual(model.hidden_size, 3840)
        self.assertEqual(model.num_heads, 16)
        self.assertEqual(model.kv_heads, 8)
        self.assertEqual(model.global_kv_heads, 1)
        self.assertEqual(model.global_head_dim, 512)
        self.assertEqual(model.head_dim, 256)
        self.assertTrue(model.shared_key_value)
        self.assertIn("encoder-free image/audio projection", model.attention_label)
        self.assertTrue({"tools", "ctx_128k", "images", "audio", "reasoning"} <= model.capabilities)
        self.assertAlmostEqual(model.quality, aa_intelligence_to_quality(25.0))
        self.assertAlmostEqual(model.token_efficiency, aa_output_tokens_to_efficiency(12.0))
        self.assertAlmostEqual(model.quality_confidence, 0.65)
        self.assertEqual(kv_bytes_per_token(model, "bf16"), 344_064)
        self.assertEqual(kv_cache_bytes_for_sequence(model, 32_768, "bf16"), 872_415_232)

    def test_gemma4_31b_catalog_and_assistant_match_official_configs(self):
        model = MODELS["g31"]

        self.assertEqual(model.total_params, 31_273_088_876)
        self.assertEqual(model.layers, 60)
        self.assertEqual(model.hidden_size, 5376)
        self.assertEqual(model.num_heads, 32)
        self.assertEqual(model.kv_heads, 16)
        self.assertEqual(model.head_dim, 256)
        self.assertEqual(model.local_attention_layers, 50)
        self.assertEqual(model.local_attention_window, 1024)
        self.assertEqual(model.global_kv_heads, 4)
        self.assertEqual(model.global_head_dim, 512)
        self.assertTrue(model.shared_key_value)
        self.assertEqual(model.max_context_tokens, 262144)

        mtp = next(p for p in model.speculative_profiles if p.method == "mtp")
        self.assertEqual(mtp.draft_layers, 4)
        self.assertEqual(mtp.exact_weight_bytes, 939_037_192)
        self.assertEqual(mtp.supported_ks, (1, 2, 4))
        self.assertTrue(mtp.shares_target_kv)
        self.assertTrue(mtp.measured_at(2))

    def test_current_qwen_dense_geometry_matches_official_configs(self):
        expected = {
            "q08": (24, 8, 2, 256, 1024, 6, 18, 16),
            "q2": (24, 8, 2, 256, 2048, 6, 18, 16),
            "q4": (32, 16, 4, 256, 2560, 8, 24, 32),
            "q9": (32, 16, 4, 256, 4096, 8, 24, 32),
            "qwen38-27b": (64, 24, 4, 256, 5120, 16, 48, 48),
        }
        for key, geometry in expected.items():
            with self.subTest(model=key):
                model = MODELS[key]
                actual = (
                    model.layers,
                    model.num_heads,
                    model.kv_heads,
                    model.head_dim,
                    model.hidden_size,
                    model.attention_layer_count,
                    model.linear_attention_layer_count,
                    model.linear_attention_head_count,
                )
                self.assertEqual(actual, geometry)
                self.assertEqual(model.linear_attention_k_head_count, 16)
                self.assertEqual(model.linear_attention_head_size, 128)
                self.assertEqual(model.linear_attention_k_head_size, 128)
                self.assertEqual(model.linear_attention_kernel_size, 4)
                self.assertEqual(model.max_context_tokens, 262144)
                if key != "qwen38-27b":
                    self.assertIn("mtp", {p.method for p in model.speculative_profiles})
                    mtp = next(p for p in model.speculative_profiles if p.method == "mtp")
                    self.assertEqual(
                        mtp.supported_ks, (1, 3, 7, 15) if key in {"q4", "q9"} else (1,)
                    )
                else:
                    self.assertEqual(
                        {p.method for p in model.speculative_profiles},
                        {
                            "dspine",
                            "qwen35-4b",
                            "qwen35-08b",
                            "llama32-1b",
                            "mtp",
                            "dflash2",
                            "dspark",
                        },
                    )

    def test_qwen38_27b_fp8_artifact_is_exact_and_smaller_than_native(self):
        model = MODELS["qwen38-27b"]
        profile = get_quantization_profile(model.key, "fp8")
        self.assertEqual(profile.source_revision, "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a")
        self.assertEqual(profile.total_weight_bytes, 30_863_648_224)
        self.assertLess(model.weight_gb("fp8"), model.weight_gb(model.native_precision_key))

    def test_lfm_catalog_entries_use_hybrid_attention_specs(self):
        expected = {
            "lfm2.5-350m": ("LFM2.5 350M", 354_483_968, 354_483_968, 16, 6, 1024, 16, 8, False),
            "lfm2.5-1.2b-instruct": (
                "LFM2.5 1.2B Instruct",
                1_170_340_608,
                1_170_340_608,
                16,
                6,
                2048,
                32,
                8,
                False,
            ),
            "lfm2.5-1.2b-thinking": (
                "LFM2.5 1.2B Thinking",
                1_170_340_608,
                1_170_340_608,
                16,
                6,
                2048,
                32,
                8,
                True,
            ),
            "lfm2-700m": ("LFM2 700M", 742_489_344, 742_489_344, 16, 6, 1536, 24, 8, False),
            "lfm2.5-2.6b": ("LFM2.5 2.6B", 2_697_198_592, 2_697_198_592, 30, 8, 2048, 32, 8, False),
            "lfm2.5-8b-a1b": ("LFM2.5 8B-A1.5B", 8_467_856_832, 1.5e9, 24, 6, 2048, 32, 8, False),
            "lfm2-24b-a2b": ("LFM2 24B-A2.3B", 23_843_661_440, 2.3e9, 40, 10, 2048, 32, 8, False),
        }

        for key, (
            name,
            total,
            active,
            layers,
            attn_layers,
            hidden_dim,
            heads,
            kv_heads,
            reasoning,
        ) in expected.items():
            with self.subTest(key=key):
                model = MODELS[key]

                self.assertEqual(model.name, name)
                self.assertEqual(model.cat, "LFM")
                self.assertEqual(model.total_params, total)
                self.assertEqual(model.active_params, active)
                self.assertEqual(model.is_moe, total != active)
                self.assertEqual(model.layers, layers)
                self.assertEqual(model.attention_layer_count, attn_layers)
                self.assertEqual(model.kv_layer_count, attn_layers)
                self.assertEqual(model.hidden_size, hidden_dim)
                self.assertEqual(model.num_heads, heads)
                self.assertEqual(model.kv_heads, kv_heads)
                self.assertEqual(model.head_dim, 64)
                self.assertIn("LIV conv", model.attention_label)
                self.assertIn("GQA", model.attention_label)
                self.assertIn("tools", model.capabilities)
                self.assertEqual("ctx_128k" in model.capabilities, key == "lfm2.5-2.6b")
                self.assertEqual("reasoning" in model.capabilities, reasoning)
                self.assertGreater(kv_cache_bytes_for_sequence(model, 32768, "bf16"), 0.0)

        self.assertAlmostEqual(
            MODELS["lfm2.5-1.2b-instruct"].quality, aa_intelligence_to_quality(8.0)
        )
        self.assertAlmostEqual(
            MODELS["lfm2.5-1.2b-instruct"].token_efficiency, aa_output_tokens_to_efficiency(4.6)
        )
        self.assertAlmostEqual(
            MODELS["lfm2.5-1.2b-thinking"].token_efficiency, aa_output_tokens_to_efficiency(31.0)
        )

    def test_nvfp4_profile_lut_uses_artifact_storage_for_gemma_31b(self):
        model = MODELS["g31"]
        profile = get_quantization_profile("g31", "nvfp4")

        self.assertIsNotNone(profile)
        self.assertEqual(profile.source_repo, "nvidia/Gemma-4-31B-IT-NVFP4")
        self.assertEqual(profile.source_kind, "exact")
        self.assertIn("language self-attention BF16", profile.retained)
        expected_storage = 2 * 10_464_098_156 + 10_404_495_360 + 1_300_561_920 + 4 * 360
        self.assertAlmostEqual(
            model.weight_bytes_per_param("nvfp4"), expected_storage / 31_273_088_876, places=9
        )
        self.assertAlmostEqual(model.kv_cache_bytes_per_elem("nvfp4"), 1.0)

    def test_qwen38_large_artifact_profiles_are_model_specific(self):
        q35 = MODELS["q35"]
        qwen = MODELS["qwen38-2.4t-a95b"]

        self.assertEqual(get_quantization_profile("q35", "nvfp4").source_kind, "exact")
        self.assertAlmostEqual(
            q35.weight_bytes_per_param("nvfp4"), 25_417_896_688 / 35_107_181_936, places=6
        )
        self.assertEqual(qwen.quantization_profile("nvfp4").total_weight_bytes, 1_444_420_107_432)
        self.assertLess(qwen.weight_gb("nvfp4"), qwen.weight_gb("fp8"))

    def test_rwkv7_g1_catalog_family_uses_recurrent_state(self):
        expected = {
            "rwkv7-g1d-01b": (191_084_544, 12, 768, False),
            "rwkv7-g1d-04b": (450_834_432, 24, 1024, False),
            "rwkv7-g1f-15b": (1_527_668_736, 24, 2048, True),
            "rwkv7-g1f-29b": (2_948_065_280, 32, 2560, True),
            "rwkv7-g1g-72b": (7_199_932_416, 32, 4096, True),
            "rwkv7-g1g-133b": (13_270_298_624, 61, 4096, True),
        }

        for key, (params, layers, hidden_dim, supports_tools) in expected.items():
            with self.subTest(key=key):
                model = MODELS[key]

                self.assertEqual(model.cat, "RWKV")
                self.assertEqual(model.total_params, params)
                self.assertEqual(model.active_params, params - 65_536 * hidden_dim)
                self.assertEqual(model.gpu_weight_bytes("bf16"), 2 * params)
                self.assertFalse(model.is_moe)
                self.assertEqual(model.layers, layers)
                self.assertEqual(model.hidden_size, hidden_dim)
                self.assertEqual(model.head_dim, 64)
                self.assertEqual(model.num_heads, hidden_dim // 64)
                self.assertEqual(model.kv_heads, 0)
                self.assertEqual(model.attention_layer_count, 0)
                self.assertEqual(model.kv_layer_count, 0)
                self.assertEqual(model.linear_attention_layer_count, layers)
                self.assertEqual(model.linear_attention_head_count, hidden_dim // 64)
                self.assertEqual(model.linear_attention_head_size, 64)
                self.assertIn("reasoning", model.capabilities)
                self.assertNotIn("ctx_128k", model.capabilities)
                self.assertEqual("tools" in model.capabilities, supports_tools)
                self.assertEqual(kv_cache_bytes_for_sequence(model, 8192, "bf16"), 0.0)
                self.assertEqual(
                    linear_attention_state_bytes(model, "bf16"),
                    layers * hidden_dim * (4 * 64 + 2 * 2),
                )

    def test_voxtral_realtime_catalog_entry_uses_streaming_profile(self):
        model = MODELS["voxtral-realtime-mini-4b"]
        profile = model.realtime_profile

        self.assertEqual(model.name, "Voxtral Mini Realtime 4B")
        self.assertEqual(model.cat, "Audio")
        self.assertEqual(model.total_params, 4_429_679_360)
        self.assertEqual(model.layers, 26)
        self.assertEqual(model.num_heads, 32)
        self.assertEqual(model.kv_heads, 8)
        self.assertEqual(model.head_dim, 128)
        self.assertEqual(model.hidden_size, 3072)
        self.assertEqual(model.local_attention_layers, 26)
        self.assertEqual(model.local_attention_window, 8192)
        self.assertTrue(model.is_asr_model)
        self.assertEqual(model.capabilities, frozenset())
        self.assertIsNotNone(profile)
        self.assertEqual(profile.target_delay_ms, 480)
        self.assertAlmostEqual(profile.audio_ms_per_token, 80.0)
        self.assertAlmostEqual(profile.tokens_per_second, 12.5)
        self.assertEqual(profile.state_tokens, 8192)
        self.assertEqual(profile.audio_encoder_params, 970_395_392)
        self.assertEqual(profile.audio_tokens_per_step, 4)
        self.assertEqual(profile.audio_attention_layers, 32)
        self.assertEqual(profile.audio_attention_heads, 32)
        self.assertEqual(profile.audio_attention_head_dim, 64)
        self.assertEqual(profile.audio_attention_window, 750)

    def test_mimo_v25_asr_catalog_entry_uses_hf_config(self):
        model = MODELS["mimo-v2.5-asr"]
        profile = model.realtime_profile

        self.assertEqual(model.name, "MiMo-V2.5-ASR 8B")
        self.assertEqual(model.cat, "Audio")
        self.assertEqual(model.size_label, "8B")
        self.assertFalse(model.is_moe)
        self.assertEqual(model.total_params, 8_018_587_648)
        self.assertEqual(model.layers, 36)
        self.assertEqual(model.num_heads, 32)
        self.assertEqual(model.kv_heads, 8)
        self.assertEqual(model.head_dim, 128)
        self.assertEqual(model.hidden_size, 4096)
        self.assertEqual(model.attention_layer_count, 36)
        self.assertEqual(model.local_attention_layers, 0)
        self.assertTrue(model.is_asr_model)
        self.assertEqual(model.capabilities, frozenset())
        self.assertIsNotNone(profile)
        self.assertEqual(
            profile.source, "XiaomiMiMo/MiMo-V2.5-ASR + XiaomiMiMo/MiMo-Audio-Tokenizer"
        )
        self.assertEqual(profile.state_tokens, 8192)
        self.assertAlmostEqual(profile.audio_ms_per_token, 160.0)
        self.assertAlmostEqual(profile.tokens_per_second, 6.25)
        self.assertEqual(profile.audio_encoder_params, 117_472_256)
        self.assertEqual(profile.audio_tokens_per_step, 1)
        self.assertEqual(profile.audio_attention_layers, 6)
        self.assertEqual(profile.audio_attention_heads, 64)
        self.assertEqual(profile.audio_attention_head_dim, 16)

    def test_vibevoice_asr_streaming_1_5b_uses_official_checkpoint(self):
        model = MODELS["microsoft-vibevoice-asr-streaming-1.5b"]
        profile = model.realtime_profile

        self.assertEqual(model.name, "Microsoft VibeVoice ASR Streaming 1.5B")
        self.assertEqual(model.cat, "Audio")
        self.assertEqual(model.total_params, 2_814_116_321)
        self.assertEqual(model.weight_bytes("bf16"), 5_628_232_642)
        self.assertEqual(model.layers, 28)
        self.assertEqual(model.hidden_size, 1536)
        self.assertEqual(model.num_heads, 12)
        self.assertEqual(model.kv_heads, 2)
        self.assertEqual(model.head_dim, 128)
        self.assertEqual(model.max_context_tokens, 65536)
        self.assertTrue(model.is_asr_model)
        self.assertTrue(model.is_streaming_asr)
        self.assertEqual(model.capabilities, frozenset())
        self.assertIsNotNone(profile)
        self.assertEqual(profile.state_tokens, 8192)
        self.assertEqual(profile.target_delay_ms, 2000)
        self.assertAlmostEqual(profile.audio_ms_per_token, 1000.0 / 7.5)
        self.assertAlmostEqual(profile.tokens_per_second, 7.5)
        self.assertIn("VibeVoice-ASR-Streaming-1.5B", profile.source)

    def test_vibevoice_asr_streaming_7b_uses_official_checkpoint(self):
        model = MODELS["microsoft-vibevoice-asr-streaming-7b"]
        profile = model.realtime_profile

        self.assertEqual(model.name, "Microsoft VibeVoice ASR Streaming 7B")
        self.assertEqual(model.cat, "Audio")
        self.assertEqual(model.total_params, 8_674_021_857)
        self.assertEqual(model.weight_bytes("bf16"), 17_348_043_714)
        self.assertEqual(model.layers, 28)
        self.assertEqual(model.hidden_size, 3584)
        self.assertEqual(model.num_heads, 28)
        self.assertEqual(model.kv_heads, 4)
        self.assertEqual(model.head_dim, 128)
        self.assertEqual(model.max_context_tokens, 131072)
        self.assertTrue(model.is_asr_model)
        self.assertTrue(model.is_streaming_asr)
        self.assertEqual(model.capabilities, frozenset())
        self.assertIsNotNone(profile)
        self.assertEqual(profile.state_tokens, 8192)
        self.assertEqual(profile.target_delay_ms, 2000)
        self.assertAlmostEqual(profile.audio_ms_per_token, 1000.0 / 7.5)
        self.assertAlmostEqual(profile.tokens_per_second, 7.5)
        self.assertIn("0.073-0.104", profile.note)

    def test_added_asr_catalog_entries_have_profiles(self):
        expected = {
            "gemma-4-e2b-asr": ("Gemma 4 E2B ASR", 5_123_178_051, False),
            "gemma-4-e4b-asr": ("Gemma 4 E4B ASR", 7_996_156_490, False),
            "gemma-4-12b-unified-asr": ("Gemma 4 12B Unified ASR", 11_959_730_224, False),
            "microsoft-vibevoice-asr-streaming-1.5b": (
                "Microsoft VibeVoice ASR Streaming 1.5B",
                2_814_116_321,
                True,
            ),
            "microsoft-vibevoice-asr-streaming-7b": (
                "Microsoft VibeVoice ASR Streaming 7B",
                8_674_021_857,
                True,
            ),
            "nvidia-nemotron-speech-streaming-0.6b": (
                "NVIDIA Nemotron Speech Streaming 0.6B",
                618_084_865,
                True,
            ),
            "nvidia-nemotron-3.5-asr-streaming-0.6b": (
                "NVIDIA Nemotron 3.5 ASR Streaming 0.6B",
                637_997_088,
                True,
            ),
            "nvidia-parakeet-unified-0.6b": ("NVIDIA Parakeet Unified 0.6B", 0.6e9, True),
            "nvidia-parakeet-realtime-eou-120m": ("NVIDIA Parakeet Realtime EOU 120M", 120e6, True),
            "nvidia-multitalker-parakeet-streaming-0.6b": (
                "NVIDIA Multitalker Parakeet Streaming 0.6B",
                0.6e9,
                True,
            ),
            "kyutai-stt-1b-en-fr": ("Kyutai STT 1B EN/FR", 1_085_355_873, True),
            "kyutai-stt-2.6b-en": ("Kyutai STT 2.6B EN", 2_713_270_113, True),
            "moonshine-streaming-tiny": ("Moonshine Streaming Tiny 34M", 44_054_721, True),
            "moonshine-streaming-small": ("Moonshine Streaming Small 123M", 140_135_225, True),
            "moonshine-streaming-medium": ("Moonshine Streaming Medium 245M", 265_898_113, True),
            "fun-asr-nano-2512": ("Fun-ASR-Nano 2512 800M", 800e6, True),
            "granite-4.0-1b-speech": ("Granite 4.0 1B Speech", 2_313_207_132, False),
            "cohere-transcribe-03-2026": ("Cohere Transcribe 03-2026 2B", 2_065_804_048, False),
            "nvidia-parakeet-tdt-0.6b-v3": ("NVIDIA Parakeet TDT 0.6B v3", 627_057_286, False),
        }

        for key, (name, params, streaming) in expected.items():
            with self.subTest(model=key):
                model = MODELS[key]
                profile = model.realtime_profile

                self.assertEqual(model.name, name)
                self.assertEqual(model.cat, "Audio")
                self.assertEqual(model.total_params, params)
                self.assertTrue(model.is_asr_model)
                self.assertEqual(model.capabilities, frozenset())
                self.assertIsNotNone(profile)
                self.assertEqual(profile.streaming, streaming)
                self.assertEqual(model.is_streaming_asr, streaming)
                self.assertEqual(model.asr_mode_label, "Realtime" if streaming else "Non-realtime")
                self.assertGreater(profile.tokens_per_second, 0)
                self.assertGreater(profile.target_delay_ms, 0)

    def test_gemma4_asr_variants_reuse_decoder_geometry_and_model_audio_frontends(self):
        expected = {
            "gemma-4-e2b-asr": ("ge2", 305e6),
            "gemma-4-e4b-asr": ("ge4", 305e6),
            "gemma-4-12b-unified-asr": ("g12", 0.0),
        }

        for asr_key, (llm_key, audio_encoder_params) in expected.items():
            with self.subTest(model=asr_key):
                model = MODELS[asr_key]
                llm = MODELS[llm_key]
                profile = model.realtime_profile

                self.assertEqual(model.layers, llm.layers)
                self.assertEqual(model.hidden_size, llm.hidden_size)
                self.assertEqual(model.num_heads, llm.num_heads)
                self.assertEqual(model.kv_heads, llm.kv_heads)
                self.assertEqual(model.max_context_tokens, llm.max_context_tokens)
                self.assertEqual(model.capabilities, frozenset())
                self.assertFalse(profile.streaming)
                self.assertEqual(profile.audio_ms_per_token, 40.0)
                self.assertEqual(profile.audio_embedding_rate, 25.0)
                self.assertEqual(profile.tokens_per_second, 6)
                self.assertEqual(profile.state_tokens, 750)
                self.assertEqual(profile.target_delay_ms, 30000)
                self.assertEqual(profile.audio_encoder_params, audio_encoder_params)

        self.assertEqual(MODELS["gemma-4-e2b-asr"].realtime_profile.audio_attention_layers, 12)
        self.assertEqual(MODELS["gemma-4-e4b-asr"].realtime_profile.audio_attention_layers, 12)
        self.assertIn(
            "no separate audio encoder", MODELS["gemma-4-12b-unified-asr"].realtime_profile.note
        )

    def test_nemotron_35_asr_streaming_catalog_entry_uses_hf_card(self):
        model = MODELS["nvidia-nemotron-3.5-asr-streaming-0.6b"]
        profile = model.realtime_profile

        self.assertEqual(model.name, "NVIDIA Nemotron 3.5 ASR Streaming 0.6B")
        self.assertEqual(model.cat, "Audio")
        self.assertEqual(model.size_label, "0.64B")
        self.assertFalse(model.is_moe)
        self.assertEqual(model.total_params, 637_997_088)
        self.assertEqual(model.layers, 24)
        self.assertEqual(model.hidden_size, 1024)
        self.assertEqual(model.local_attention_layers, 24)
        self.assertEqual(model.local_attention_window, 56)
        self.assertIn("Prompted", model.attention_label)
        self.assertTrue(model.is_asr_model)
        self.assertEqual(model.capabilities, frozenset())
        self.assertIsNotNone(profile)
        self.assertEqual(profile.source, "nvidia/nemotron-3.5-asr-streaming-0.6b")
        self.assertEqual(profile.state_tokens, 56)
        self.assertEqual(profile.target_delay_ms, 560)
        self.assertAlmostEqual(profile.audio_ms_per_token, 80.0)
        self.assertAlmostEqual(profile.audio_chunk_seconds, 0.56)

    def test_embedding_catalog_entries_cover_dense_and_late_modes(self):
        expected = {
            "meta-encoder-v1": ("single", 6656, 16384),
            "denseon": ("single", 768, 512),
            "lateon": ("late", 128, 300),
            "bge-m3": ("hybrid", 1024, 8192),
            "mxbai-embed-large-v1": ("single", 1024, 512),
            "mxbai-embed-2d-large-v1": ("single", 1024, 512),
            "mxbai-embed-xsmall-v1": ("single", 384, 4096),
            "deepset-mxbai-embed-de-large-v1": ("single", 1024, 512),
            "mxbai-edge-colbert-v0-17m": ("late", 48, 512),
            "mxbai-edge-colbert-v0-32m": ("late", 64, 512),
            "modernbert-embed-base": ("single", 768, 8192),
            "kalm-mini-it-v15": ("single", 896, 512),
            "pplx-embed-v1-0.6b": ("single", 1024, 32768),
            "pplx-embed-v1-4b": ("single", 2560, 32768),
            "pplx-embed-v1-late-0.6b": ("late", 128, 512),
            "cohere-embed-v4-0": ("single", 1536, 128000),
            "nvidia-nemotron-3-embed-8b": ("single", 4096, 32768),
            "nvidia-nemotron-3-embed-1b": ("single", 2048, 32768),
        }

        for key, (kind, dim, max_len) in expected.items():
            with self.subTest(key=key):
                model = MODELS[key]
                profile = model.embedding_profile

                self.assertEqual(model.cat, "Embeddings")
                self.assertTrue(model.is_embedding_model)
                self.assertEqual(model.capabilities, frozenset())
                self.assertIsNotNone(profile)
                self.assertEqual(profile.kind, kind)
                self.assertEqual(profile.output_dim, dim)
                self.assertEqual(profile.max_sequence_length, max_len)

        self.assertEqual(MODELS["lateon"].embedding_profile.late_interaction_dim, 128)
        self.assertEqual(MODELS["bge-m3"].embedding_profile.late_interaction_dim, 1024)
        self.assertEqual(
            MODELS["mxbai-edge-colbert-v0-17m"].embedding_profile.late_interaction_dim, 48
        )
        self.assertEqual(
            MODELS["mxbai-edge-colbert-v0-32m"].embedding_profile.late_interaction_dim, 64
        )

    def test_nemotron_3_embed_entries_use_official_encoder_configs(self):
        expected = {
            "nvidia-nemotron-3-embed-8b": (7_952_683_008, 34, 4096, 32, 8, 128, 4096),
            "nvidia-nemotron-3-embed-1b": (1_140_918_272, 16, 2048, 24, 8, 128, 2048),
        }
        for key, (
            params,
            layers,
            hidden,
            heads,
            kv_heads,
            head_dim,
            output_dim,
        ) in expected.items():
            with self.subTest(key=key):
                model = MODELS[key]
                profile = model.embedding_profile

                self.assertEqual(model.total_params, params)
                self.assertEqual(model.active_params, params)
                self.assertFalse(model.is_moe)
                self.assertEqual(model.layers, layers)
                self.assertEqual(model.hidden_size, hidden)
                self.assertEqual(model.num_heads, heads)
                self.assertEqual(model.kv_heads, kv_heads)
                self.assertEqual(model.head_dim, head_dim)
                self.assertIsNotNone(profile)
                self.assertEqual(profile.output_dim, output_dim)
                self.assertEqual(profile.max_sequence_length, 32768)
                self.assertEqual(profile.pooling, "mean")
                self.assertIn("nvidia/Nemotron-3-Embed", profile.source)

        nvfp4 = get_quantization_profile("nvidia-nemotron-3-embed-1b", "nvfp4")
        self.assertIsNotNone(nvfp4)
        self.assertEqual(nvfp4.source_repo, "nvidia/Nemotron-3-Embed-1B-NVFP4")
        self.assertEqual(nvfp4.source_revision, "c01600056187dba44bd712346cedb1e57fa50220")
        self.assertEqual(nvfp4.source_kind, "exact")
        self.assertEqual(nvfp4.total_weight_bytes, 1_027_789_672)

    def test_minimax_m3_uses_official_sparse_moe_config(self):
        model = MODELS["minimax3"]

        self.assertEqual(model.name, "MiniMax M3 428B-A23B")
        self.assertEqual(model.total_params, 427_040_140_160)
        self.assertEqual(model.active_params, 23e9)
        self.assertTrue(model.is_moe)
        self.assertEqual(model.layers, 60)
        self.assertEqual(model.hidden_size, 6144)
        self.assertEqual(model.num_heads, 64)
        self.assertEqual(model.kv_heads, 4)
        self.assertEqual(model.head_dim, 128)
        self.assertEqual(model.max_context_tokens, 1_048_576)
        self.assertEqual(model.moe_intermediate_dim, 3072)
        self.assertEqual(model.moe_routed_experts, 128)
        self.assertEqual(model.moe_active_experts, 4)
        self.assertEqual(model.moe_shared_experts, 1)
        self.assertEqual(model.sparse_attention_top_k, 2048)
        self.assertEqual(model.sparse_indexer_heads, 4)
        self.assertEqual(model.sparse_indexer_head_dim, 128)
        self.assertIn("images", model.capabilities)
        self.assertIn("reasoning", model.capabilities)
        self.assertIn("mtp", {profile.method for profile in model.speculative_profiles})

    def test_embedding_quality_scores_are_sourced(self):
        expected_quality = {
            "meta-encoder-v1": 0.5,
            "denseon": 0.5620,
            "lateon": 0.5722,
            "bge-m3": 0.5288,
            "mxbai-embed-large-v1": 0.5439,
            "mxbai-embed-2d-large-v1": 0.5142,
            "mxbai-embed-xsmall-v1": 0.4280,
            "deepset-mxbai-embed-de-large-v1": 0.5170,
            "mxbai-edge-colbert-v0-17m": 0.4900,
            "mxbai-edge-colbert-v0-32m": 0.5210,
            "modernbert-embed-base": 0.5289,
            "kalm-mini-it-v15": 0.5165,
            "pplx-embed-v1-0.6b": 0.6541,
            "pplx-embed-v1-4b": 0.6966,
            "pplx-embed-v1-late-0.6b": 0.5661,
            "cohere-embed-v4-0": 0.7700,
            "nvidia-nemotron-3-embed-8b": 0.7846,
            "nvidia-nemotron-3-embed-1b": 0.5000,
            "pplx-embed-v2-late-0.6b": 0.5,
            "pplx-embed-v2-late-9b": 0.5,
            "embeddinggemma-2": 0.5,
        }
        expected_decontaminated_beir = {
            "denseon": 0.5771,
            "lateon": 0.6036,
            "modernbert-embed-base": 0.5442,
            "pplx-embed-v1-0.6b": 0.5850,
        }

        self.assertEqual(
            EMBEDDING_QUALITY_PLACEHOLDER,
            frozenset(
                {
                    "meta-encoder-v1",
                    "nvidia-nemotron-3-embed-1b",
                    "pplx-embed-v2-late-0.6b",
                    "pplx-embed-v2-late-9b",
                    "embeddinggemma-2",
                }
            ),
        )
        expected_quality.update(
            {
                "qwen3-embedding-0.6b": 0.6464,
                "qwen3-embedding-4b": 0.6960,
                "qwen3-embedding-8b": 0.7088,
                "nomic-embed-text-v2-moe": 0.5286,
                "jina-code-embeddings-0.5b": 0.7872,
                "jina-code-embeddings-1.5b": 0.7894,
                "qwen3-vl-embedding-2b": 0.6712,
                "qwen3-vl-embedding-8b": 0.6941,
                "vultronretrieverflash-qwen3.5-0.8b": 0.5616,
                "vultronretrievercore-qwen3.5-4.5b": 0.6357,
                "vultronretrieverprime-qwen3.5-8b": 0.6426,
            }
        )
        self.assertEqual(set(PUBLISHED_EMBEDDING_QUALITY), set(expected_quality))
        self.assertEqual(set(EMBEDDING_QUALITY_SOURCES), set(expected_quality))
        self.assertEqual(
            set(PUBLISHED_EMBEDDING_DECONTAMINATED_BEIR), set(expected_decontaminated_beir)
        )
        self.assertEqual(
            set(EMBEDDING_DECONTAMINATED_BEIR_SOURCES), set(expected_decontaminated_beir)
        )
        for key, score in expected_quality.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(PUBLISHED_EMBEDDING_QUALITY[key], score)
                self.assertGreater(len(EMBEDDING_QUALITY_SOURCES[key]), 20)
        for key, score in expected_decontaminated_beir.items():
            with self.subTest(key=key):
                self.assertAlmostEqual(PUBLISHED_EMBEDDING_DECONTAMINATED_BEIR[key], score)
                self.assertIn("Decontaminated BEIR", EMBEDDING_DECONTAMINATED_BEIR_SOURCES[key])

    def test_embedding_estimator_caps_sequence_and_counts_vectors(self):
        model = MODELS["lateon"]

        self.assertEqual(embedding_sequence_length(model, 1024), 300)
        self.assertEqual(embedding_vectors_per_input(model, 300), 300)

        result = compute_embedding(
            model,
            (1, 1, 1),
            8,
            1024,
            GPUS["L4"],
            0.90,
            2.0,
            "bf16",
            EfficiencyParams(),
        )

        self.assertIsNotNone(result)
        self.assertGreater(result.rps, 0)
        self.assertEqual(result.seq_len, 300)
        self.assertEqual(result.vectors_per_input, 300)

    def test_embedding_estimator_uses_document_size_distribution(self):
        model = MODELS["denseon"]
        stats = embedding_doc_stats(
            model, EMBEDDING_DOC_PRESETS["Doc"], EMBEDDING_DOC_BUCKETS, "bf16"
        )

        self.assertLessEqual(stats.mean_seq_len, 512)
        self.assertGreaterEqual(stats.p90_seq_len, stats.p50_seq_len)
        self.assertGreater(stats.mean_output_bytes_per_input, 0)

        result = compute_embedding_distribution(
            model,
            (1, 1, 1),
            8,
            EMBEDDING_DOC_PRESETS["Doc"],
            EMBEDDING_DOC_BUCKETS,
            GPUS["L4"],
            0.90,
            2.0,
            "bf16",
            EfficiencyParams(),
        )

        self.assertIsNotNone(result)
        self.assertGreater(result.rps, 0)
        self.assertEqual(result.seq_len, round(stats.mean_seq_len))
        self.assertEqual(result.p90_seq_len, stats.p90_seq_len)

    def test_current_flagship_moe_models_have_quality_anchors(self):
        self.assertAlmostEqual(MODELS["kimi-k3"].quality, aa_intelligence_to_quality(57.0))
        self.assertAlmostEqual(MODELS["deepseek-v4-pro"].quality, aa_intelligence_to_quality(52.0))

    def test_every_servable_model_has_a_quality_anchor(self):
        self.assertEqual(text_models_missing_quality_anchors(), [])
        self.assertEqual(cloud_models_missing_quality_anchors(), [])
        self.assertTrue(AA_QUALITY_PLACEHOLDER <= MODELS.keys())
        self.assertFalse(set(AA_QUALITY_PLACEHOLDER) & set(AA_MODEL_METRICS))

    def test_quality_side_tables_have_no_dangling_keys(self):
        self.assertTrue(set(AA_MODEL_METRICS) <= set(MODELS))
        self.assertTrue(set(AA_MODEL_QUALITY_CONFIDENCE) <= set(MODELS))
        self.assertTrue(set(AA_CLOUD_METRICS) <= set(CLOUD_MODELS))
        self.assertTrue(set(GPU_FP4_FLOPS) <= set(GPUS))
        self.assertTrue(set(GPU_TDP_WATTS) <= set(GPUS))

    def test_speculative_profiles_are_well_formed(self):
        from data import NGRAM_SPECULATIVE_PROFILE, SPEC_METHODS

        kv_overhead_bounds = {
            "mtp": (0.0, 0.1),
            "eagle3": (0.0, 0.15),
            "dflash": (0.0, 0.2),
            "dspark": (0.0, 0.25),
            "dspine": (0.0, 0.25),
            "qwen35-4b": (0.0, 1.0),
            "qwen35-08b": (0.0, 1.0),
            "llama32-1b": (0.0, 1.0),
            "ngram": (0.0, 0.0),
        }
        seen = 0
        for key, model in MODELS.items():
            for profile in model.speculative_profiles:
                with self.subTest(model=key, method=profile.method):
                    self.assertIn(profile.method, SPEC_METHODS)
                    self.assertGreater(profile.acceptance_alpha, 0.0)
                    self.assertLess(profile.acceptance_alpha, 1.0)
                    self.assertGreaterEqual(profile.default_k, 1)
                    self.assertGreater(profile.draft_params, 0.0)
                    self.assertGreaterEqual(
                        profile.draft_params, profile.active_params or profile.draft_params
                    )
                    self.assertGreaterEqual(profile.exact_weight_bytes, 0.0)
                    lo, hi = kv_overhead_bounds.get(profile.method, (0.0, 0.0))
                    self.assertGreaterEqual(profile.kv_overhead, lo)
                    self.assertLessEqual(profile.kv_overhead, hi)
                    self.assertTrue(profile.source.startswith("http"))
                    self.assertTrue(profile.note)
                    self.assertEqual(tuple(sorted(set(profile.supported_ks))), profile.supported_ks)
                    self.assertTrue(all(1 <= k <= 32 for k in profile.supported_ks))
                    alpha_by_k = dict(profile.acceptance_alpha_by_k)
                    self.assertEqual(len(alpha_by_k), len(profile.acceptance_alpha_by_k))
                    self.assertTrue(all(0.0 < alpha < 1.0 for alpha in alpha_by_k.values()))
                    if profile.supported_ks and alpha_by_k:
                        self.assertTrue(set(alpha_by_k) <= set(profile.supported_ks))
                    seen += 1
        self.assertGreaterEqual(seen, 20)

        # The n-gram proposer is training-free: no draft weights and no draft KV.
        self.assertEqual(NGRAM_SPECULATIVE_PROFILE.draft_params, 0.0)
        self.assertEqual(NGRAM_SPECULATIVE_PROFILE.kv_overhead, 0.0)

    def test_ngram_only_resolves_for_legacy_text_selections(self):
        from data import NGRAM_SPECULATIVE_PROFILE

        for key, model in MODELS.items():
            with self.subTest(model=key):
                available = model.available_spec_profiles
                self.assertNotIn(NGRAM_SPECULATIVE_PROFILE, available)
                if model.is_asr_model or model.is_embedding_model or model.is_decision_model:
                    self.assertEqual(available, ())
                    self.assertIsNone(model.spec_profile("ngram"))
                else:
                    self.assertIs(model.spec_profile("ngram"), NGRAM_SPECULATIVE_PROFILE)

    def test_native_mtp_models_are_flagged(self):
        # Models with documented native MTP heads must expose an mtp profile.
        for key in (
            "glm45a",
            "g31",
            "q08",
            "q2",
            "q4",
            "q9",
            "mimo-v2.5-pro",
        ):
            with self.subTest(model=key):
                methods = {p.method for p in MODELS[key].speculative_profiles}
                self.assertIn("mtp", methods)

        # DFlash attach points with published checkpoints.
        self.assertNotIn(
            "mtp", {p.method for p in MODELS["deepseek-v4-flash"].speculative_profiles}
        )
        self.assertIn(
            "dspark", {p.method for p in MODELS["deepseek-v4-flash"].speculative_profiles}
        )
        self.assertIn("mtp", {p.method for p in MODELS["g12"].speculative_profiles})

    def test_every_model_key_matches_its_catalog_key(self):
        """calc.py keys its geometry caches on ``m.key``.

        ``_KV_ELEMS_CACHE``, ``_KV_BYTES_CACHE``, ``_LINEAR_STATE_CACHE`` and
        ``_REPLICA_KV_CACHE`` all assume ``m.key`` uniquely identifies a model's
        geometry. A derived entry built with ``dataclasses.replace()`` that does
        not override ``key=`` would silently share the parent's cache slots and
        return the parent's KV-cache numbers -- with no exception raised.
        """
        for key, model in MODELS.items():
            with self.subTest(model=key):
                self.assertEqual(
                    model.key,
                    key,
                    f"MODELS['{key}'] carries key='{model.key}'; a derived entry "
                    "must pass key= to dataclasses.replace()",
                )

    def test_every_family_entry_is_reachable_through_model_order(self):
        """A family entry missing from MODEL_ORDER never reaches MODELS.

        ``data/models.py`` builds MODELS by walking MODEL_ORDER, so an entry
        added to ``models_text.py``/``models_embedding.py``/``models_asr.py``
        without a MODEL_ORDER line is silently dropped from the catalog and the
        picker. ``data/models.py`` raises at import; this asserts the same
        invariant where the suite can name it.
        """
        declared = set(data_models._INITIAL_MODELS)
        ordered = set(data_models.MODEL_ORDER)
        self.assertEqual(
            sorted(declared - ordered),
            [],
            "model(s) defined in a family module but absent from MODEL_ORDER",
        )
        self.assertEqual(
            sorted(ordered - declared),
            [],
            "MODEL_ORDER names key(s) no family module defines",
        )

    def test_catalog_order_is_model_order_then_derived_asr(self):
        self.assertEqual(
            tuple(MODELS),
            data_models.MODEL_ORDER + data_models.DERIVED_ASR_ORDER,
            "MODELS iteration order drives picker order; a duplicate key or a "
            "stray insertion has reordered the catalog",
        )
        self.assertEqual(len(MODELS), len(set(MODELS)))

    def test_derived_asr_order_matches_the_entries_actually_built(self):
        built = tuple(key for key in MODELS if key not in set(data_models.MODEL_ORDER))
        self.assertEqual(
            built,
            data_models.DERIVED_ASR_ORDER,
            "DERIVED_ASR_ORDER is out of step with the MODELS.update() block",
        )

    def test_muse_glimmer_geometry_and_exact_nvfp4_artifact(self):
        model = MODELS["muse-glimmer-30b"]
        profile = get_quantization_profile(model.key, "nvfp4")

        self.assertEqual(model.total_params, 29_776_626_688)
        self.assertEqual(model.layers, 52)
        self.assertEqual(model.hidden_size, 6656)
        self.assertEqual((model.num_heads, model.kv_heads, model.head_dim), (32, 2, 128))
        self.assertEqual(model.local_attention_layers, 39)
        self.assertEqual(model.local_attention_window, 2048)
        self.assertEqual(model.max_context_tokens, 131072)
        self.assertIn("images", model.capabilities)
        self.assertEqual(profile.total_weight_bytes_override, 24_669_346_036)
        self.assertEqual(profile.source_revision, "47818374517751c48c55cde2621594926b1888b6")

    def test_hy4_preview_geometry_and_uncalibrated_mtp_boundary(self):
        model = MODELS["hy4-preview"]

        self.assertEqual(
            (model.total_params, model.active_params), (779_960_992_733, 48_315_154_333)
        )
        self.assertEqual((model.layers, model.hidden_size), (78, 6144))
        self.assertEqual((model.mla_kv_dim, model.mla_rope_dim), (512, 64))
        self.assertEqual(model.sparse_attention_top_k, 2048)
        self.assertEqual(model.sparse_indexer_layers, 21)
        self.assertEqual((model.moe_routed_experts, model.moe_active_experts), (256, 8))
        self.assertEqual(model.max_context_tokens, 1_048_576)
        self.assertEqual(model.native_precision, "fp8")
        self.assertTrue(model.spec_profile("mtp").weights_in_target)
        self.assertFalse(model.spec_profile("mtp").acceptance_measured)

    def test_new_nvfp4_artifacts_use_pinned_exact_footprints(self):
        expected = {
            "qwen38-27b": (21_921_428_072, "dbb8f445b3145f8a4c18ddc769f032d57d32867c"),
            "qwen38-flash-next": (132_639_846_394, "fc694b54fb0174e0913e6adf86691ef85a4ead47"),
            "glm53f": (204_419_110_596, "09b04e5e74bca08ca8549fc736d4cdd8624bfde3"),
        }
        for key, (size, revision) in expected.items():
            with self.subTest(model=key):
                profile = get_quantization_profile(key, "nvfp4")
                self.assertEqual(profile.total_weight_bytes_override, size)
                self.assertEqual(profile.source_revision, revision)
                self.assertEqual(profile.captured_at, "2026-09-16")


if __name__ == "__main__":
    unittest.main()
