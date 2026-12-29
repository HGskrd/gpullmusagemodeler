"""Primary-source hosted pricing snapshot captured 2026-11-11 and refreshed through 2026-12-18.

Quality/verbosity are explicit predecessor proxies, assigned by cloud.py.
Rates are USD per million tokens; storage is USD per million token-hours.
"""

CLOUD_RELEASE_PROXIES = {
    "gpt-6.2-astra": "gpt-6-astra",
    "gpt-6.2-sol": "gpt-5.6-sol",
    "gpt-6.1-sol": "gpt-5.6-sol",
    "gpt-6.1-terra": "gpt-5.6-terra",
    "gpt-6-luna": "gpt-5.6-luna",
    "claude-fable-5.2": "claude-fable",
    "gemini-4-carbon": "gemini-pro",
    "gemini-4-neon": "gemini-pro",
    "gemini-4-hydrogen": "gemini-3.8-flash",
    "gemini-4-argon": "gemini-pro",
    "grok-4.7": "grok-4.6",
    "minimax-m3.1-flash": "deepseek-v4-flash",
    "qwen4-max": "deepseek-v4-pro",
    "qwen4-35b-a3b": "deepseek-v4-flash",
    "hy4": "deepseek-v4-pro",
    "hy4-flash": "deepseek-v4-flash",
    "glm-5.4": "deepseek-v4-pro",
    "amazon-ergo": "deepseek-v4-pro",
}

_CAPTURED_20261122 = frozenset(
    {"gpt-6.2-astra", "gpt-6.2-sol", "gemini-4-neon", "gemini-4-hydrogen", "qwen4-max"}
)
_CAPTURED_20261206 = frozenset({"gemini-4-argon", "glm-5.4", "amazon-ergo", "qwen4-35b-a3b"})


def apply_cloud_release_updates(models: dict, preview: dict) -> None:
    """Keep stable old identities and current/historical price snapshots separate."""
    captured = "2026-11-11"
    captured_nov22 = "2026-11-22"
    proxy_note = (
        "Quality and verbosity use an uncalibrated predecessor/deployment-class proxy; "
        "they are not measurements of this release."
    )
    for suffix, parent, released, inp, cached, out, supports_flex, has_ultrafast in (
        ("6.2-astra", "gpt-6-astra", "2026-11-17", 8.0, 0.40, 40.0, False, True),
        ("6.2-sol", "gpt-5.6-sol", "2026-11-17", 2.0, 0.10, 10.0, False, True),
        ("6.1-sol", "gpt-5.6-sol", "2026-09-29", 2.0, 0.10, 10.0, True, True),
        ("6.1-terra", "gpt-5.6-terra", "2026-10-26", 1.0, 0.05, 5.0, True, False),
        ("6-luna", "gpt-5.6-luna", "2026-09-22", 0.10, 0.01, 0.50, True, False),
    ):
        key = f"gpt-{suffix}"
        multipliers = {"fast": 2.0, "batch": 0.5}
        tiers = ["standard", "fast", "batch"]
        if supports_flex:
            multipliers["flex"] = 0.5
            tiers.append("flex")
        if suffix in {"6.2-astra", "6.2-sol", "6.1-terra", "6-luna"}:
            multipliers["background_2h"] = 0.7
            multipliers["background_8h"] = 0.6
            tiers.extend(("background_2h", "background_8h"))
        if has_ultrafast:
            multipliers["ultrafast"] = 3.0 if suffix.startswith("6.2-") else 6.0
            tiers.append("ultrafast")
        models[key] = {
            "label": "GPT-" + suffix.replace("-", " ").title(),
            "vendor": "OpenAI",
            "api_model": key,
            "released_at": released,
            "in_per_m": inp,
            "cached_in_per_m": cached,
            "out_per_m": out,
            "cache_write_per_m": inp * 1.25,
            "cache_write_12h_per_m": inp * 2.5,
            "default_cache_write_ttl": "30m",
            "long_context_threshold_tokens": 272_000,
            "long_context_in_per_m": inp * 2,
            "long_context_cached_in_per_m": cached * 2,
            "long_context_out_per_m": out * 1.5,
            "long_context_cache_write_per_m": inp * 2.5,
            "long_context_cache_write_12h_per_m": inp * 5,
            "max_context_tokens": 1_050_000,
            "max_input_tokens": 922_000,
            "max_output_tokens": 128_000,
            "service_tier_price_multipliers": multipliers,
            "supported_service_tiers": tuple(tiers),
            "region_price_multipliers": {"regional": 1.1},
            "pricing_source": f"https://developers.openai.com/api/docs/models/{key}",
            "price_note": (
                "Ultrafast promotion is 3x Standard through 2027-02-28 (6x starting 2027-03-01). "
                if suffix.startswith("6.2-")
                else ""
            )
            + (
                "Flex processing is winding down and unsupported on new GPT-6.2 models. "
                if not supports_flex
                else ""
            )
            + proxy_note,
        }
        if suffix.startswith("6.2-"):
            models[key]["future_pricing"] = {
                "effective_at": "2027-03-01T00:00:00-08:00",
                "service_tier_price_multipliers": {**multipliers, "ultrafast": 6.0},
            }
        # Existing releases keep their own identities and captured prices.
        models[parent].update(max_input_tokens=922_000, max_output_tokens=128_000)
    for _key, row in models.items():
        if row["vendor"] == "OpenAI":
            row.setdefault("default_cache_write_ttl", "30m")
            row.setdefault("cache_write_12h_per_m", row["in_per_m"] * 2.5)
            row.setdefault("long_context_cache_write_12h_per_m", row["in_per_m"] * 5)
        elif row["vendor"] == "Anthropic":
            row.setdefault("default_cache_write_ttl", "5m")
    models["gpt-5.6-sol"].update(
        in_per_m=5.00,
        cached_in_per_m=0.50,
        cache_write_per_m=6.25,
        cache_write_12h_per_m=12.50,
        out_per_m=30.00,
        long_context_in_per_m=10.00,
        long_context_cached_in_per_m=1.00,
        long_context_cache_write_per_m=12.50,
        long_context_cache_write_12h_per_m=25.00,
        long_context_out_per_m=45.00,
        pricing_source="https://developers.openai.com/api/docs/models/gpt-5.6-sol",
        pricing_captured_at="2026-12-06",
        price_note=(
            "Standard post-promotion rates effective 2026-12-01 ($5/$0.50/$30 short; "
            "2x input and 1.5x output above 272K). Historical Aug 21-Nov 30 promo "
            "($4/$0.40/$20 short; $8/$0.80/$30 long context) retained for explicit dates."
        ),
        pricing_history=(
            {
                "effective_at": "2026-08-21",
                "in_per_m": 4.00,
                "cached_in_per_m": 0.40,
                "cache_write_per_m": 5.00,
                "cache_write_12h_per_m": 10.00,
                "out_per_m": 20.00,
                "long_context_in_per_m": 8.00,
                "long_context_cached_in_per_m": 0.80,
                "long_context_cache_write_per_m": 10.00,
                "long_context_cache_write_12h_per_m": 20.00,
                "long_context_out_per_m": 30.00,
            },
            {
                "effective_at": "2026-12-01",
                "in_per_m": 5.00,
                "cached_in_per_m": 0.50,
                "cache_write_per_m": 6.25,
                "cache_write_12h_per_m": 12.50,
                "out_per_m": 30.00,
                "long_context_in_per_m": 10.00,
                "long_context_cached_in_per_m": 1.00,
                "long_context_cache_write_per_m": 12.50,
                "long_context_cache_write_12h_per_m": 25.00,
                "long_context_out_per_m": 45.00,
            },
        ),
    )
    models["claude-fable-5.2"] = {
        "label": "Claude Fable 5.2",
        "vendor": "Anthropic",
        "api_model": "claude-fable-5-2",
        "released_at": "2026-11-09",
        "in_per_m": 8.0,
        "cached_in_per_m": 0.20,
        "out_per_m": 40.0,
        "cache_write_per_m": 10.0,
        "cache_write_1h_per_m": 16.0,
        "default_cache_write_ttl": "5m",
        "max_context_tokens": 1_000_000,
        "max_output_tokens": 128_000,
        "pricing_source": "https://platform.claude.com/docs/en/about-claude/pricing",
        "price_note": proxy_note,
    }
    for variant, released in (("argon", "2026-10-13"), ("carbon", "2026-11-10")):
        key = f"gemini-4-{variant}"
        models[key] = {
            "label": f"Gemini 4 {variant.title()}",
            "vendor": "Google",
            "api_model": key,
            "released_at": released,
            "in_per_m": 2.0,
            "cached_in_per_m": 0.10,
            "out_per_m": 10.0,
            "max_context_tokens": 1_048_576,
            "max_output_tokens": 65_536,
            "cache_mode": "implicit_only",
            "future_pricing": {
                "effective_at": "2026-12-01",
                "in_per_m": 4.0,
                "cached_in_per_m": 0.20,
                "out_per_m": 20.0,
            },
            "pricing_source": "https://aistudio.google.com/docs/pricing",
            "price_note": "Introductory rates through November 30. Unified input/thinking/output "
            "context. Ordinary synchronous output cap; multihop long-decode "
            "continuation and repeated-input billing are not simulated. " + proxy_note,
        }
    for variant, released, inp, cached, out in (
        ("neon", "2026-11-18", 3.0, 0.15, 15.0),
        ("hydrogen", "2026-11-12", 1.5, 0.075, 7.5),
    ):
        key = f"gemini-4-{variant}"
        models[key] = {
            "label": f"Gemini 4 {variant.title()}",
            "vendor": "Google",
            "api_model": key,
            "released_at": released,
            "in_per_m": inp,
            "cached_in_per_m": cached,
            "out_per_m": out,
            "max_context_tokens": 1_048_576,
            "max_output_tokens": 65_536,
            "cache_mode": "implicit_only",
            "pricing_source": "https://aistudio.google.com/docs/pricing",
            "price_note": "Standard GA rates. Unified input/thinking/output context. Ordinary "
            "synchronous output cap; multihop long-decode continuation and repeated-input "
            "billing are not simulated. " + proxy_note,
        }
    models["gemini-4-argon"].update(
        legacy=True, redirect_at="2026-12-15", redirect_to="gemini-4-carbon"
    )
    models["gemini-4-argon"]["price_note"] = (
        "Deprecated 2026-12-01; effective 2026-12-15 removed from Google AI Studio and "
        "API calls auto-route to gemini-4-carbon at Carbon rates ($4/$0.20/$20). "
        "Introductory $2/$0.10/$10 rates applied through 2026-11-30. Unified "
        "input/thinking/output context. Ordinary synchronous output cap; multihop "
        "long-decode continuation and repeated-input billing are not simulated. " + proxy_note
    )
    models["gemini-3.7-flash"]["price_note"] = (
        "Deprecated 2026-10-08; retained for saved-scenario compatibility. "
        "Promotional rates published through 2026-12-31."
    )
    models["grok-4.7"] = {
        "label": "Grok 4.7",
        "vendor": "xAI",
        "api_model": "grok-4.7",
        "released_at": "2026-09-21",
        "in_per_m": 2.0,
        "cached_in_per_m": 0.5,
        "out_per_m": 6.0,
        "max_context_tokens": 500_000,
        "long_context_threshold_tokens": 200_000,
        "long_context_threshold_inclusive": True,
        "long_context_in_per_m": 4.0,
        "long_context_cached_in_per_m": 1.0,
        "long_context_out_per_m": 12.0,
        "supported_service_tiers": ("standard", "batch"),
        "service_tier_price_multipliers": {"batch": 0.8},
        "region_price_multipliers": {"us": 1.1},
        "pricing_source": "https://docs.x.ai/developers/pricing",
        "price_note": proxy_note,
    }
    models["minimax-m3.1-flash"] = {
        "label": "MiniMax M3.1 Flash",
        "vendor": "MiniMax",
        "api_model": "MiniMax-M3.1-Flash",
        "released_at": "2026-10-19",
        "in_per_m": 0.15,
        "cached_in_per_m": 0.015,
        "out_per_m": 0.60,
        "max_context_tokens": 1_000_000,
        "max_output_tokens": 524_288,
        "supported_service_tiers": ("standard",),
        "pricing_source": "https://www.minimax.io/blog/minimax-m31f",
        "price_note": "Native MiniMax endpoint; output maximum from its official OpenAPI. "
        + proxy_note,
    }
    models["qwen4-max"] = {
        "label": "Qwen4-Max",
        "vendor": "Alibaba",
        "api_model": "qwen4-max",
        "released_at": "2026-11-16",
        "in_per_m": 1.50,
        "cached_in_per_m": 0.075,
        "out_per_m": 4.50,
        "cache_write_per_m": 1.875,
        "cache_write_1h_per_m": 3.00,
        "default_cache_write_ttl": "5m",
        "max_context_tokens": 1_000_000,
        "supported_service_tiers": ("standard", "batch"),
        "service_tier_price_multipliers": {"batch": 0.5},
        "cache_disabled_service_tiers": ("batch",),
        "max_output_tokens": 131_072,
        "max_thinking_output_tokens": 262_144,
        "region_prices": {
            "global": {
                "in_per_m": 1.413,
                "cached_in_per_m": 0.071,
                "out_per_m": 4.24,
                "cache_write_per_m": None,
                "cache_write_1h_per_m": None,
                "service_tier_component_multipliers": {"batch": {"in_per_m": 0.707 / 1.413}},
            }
        },
        "pricing_source": "https://www.alibabacloud.com/help/en/model-studio/model-pricing",
        "price_note": "Alibaba Cloud Model Studio International (Singapore) list rates "
        "($1.50/$0.075/$4.50; 5m write $1.875, 1h write $3.00). Global/Beijing region "
        "rates are $1.413/$0.071/$4.24 (Batch $0.707/$2.12). Cap is 131,072 by default, "
        "262,144 including thinking in thinking mode. File Batch has no cache discount. "
        + proxy_note,
    }
    # USD comparison uses the exchange-rate approximation implied by Tencent's
    # published 2 CNY / about $0.281 Flash output rate. Billing itself is in CNY.
    usd_per_cny = 0.1405
    for key, label, released, cny_rates, standard_from in (
        ("hy4", "Hy4", "2026-11-04", (6, 0.30, 18), "2027-01-01T00:00:00+08:00"),
        ("hy4-flash", "Hy4 flash", "2026-11-16", (0.50, 0.02, 2), "2026-11-30T12:00:00+08:00"),
    ):
        rate_fields = ("in_per_m", "cached_in_per_m", "out_per_m")
        standard = {field: amount * usd_per_cny for field, amount in zip(rate_fields, cny_rates)}
        models[key] = {
            "label": f"Tencent {label} · TokenHub",
            "vendor": "Tencent",
            "api_model": key,
            "released_at": released,
            **{field: rate * 0.5 for field, rate in standard.items()},
            "future_pricing": {"effective_at": standard_from, **standard},
            "max_context_tokens": 1_048_576,
            "max_input_tokens": 960_000,
            "max_output_tokens": 64_000,
            "cache_mode": "implicit_only",
            "supported_service_tiers": ("standard",),
            "pricing_source": "https://cloud.tencent.com/document/product/1823/130055/",
            "price_note": (
                f"TokenHub Guangzhou/Singapore list rates (CNY per million input / cached input "
                f"/ output): {cny_rates[0]:g} / {cny_rates[1]:g} / {cny_rates[2]:g}. "
                f"50% promotion ends at {standard_from} Beijing time. USD values are estimates "
                f"using Tencent's launch conversion (USD {usd_per_cny} per CNY). "
                "TokenHub lists 960K input and 64K output. K is conservatively decimal. "
                + proxy_note
            ),
        }
    models["qwen4-35b-a3b"] = {
        "label": "Qwen4 35B-A3B · Model Studio",
        "vendor": "Alibaba",
        "api_model": "qwen4-35b-a3b",
        "released_at": "2026-12-03",
        "in_per_m": 0.06,
        "cached_in_per_m": 0.06,
        "out_per_m": 0.36,
        "default_cache_write_ttl": "5m",
        "max_context_tokens": 1_048_576,
        "supported_service_tiers": ("standard", "batch"),
        "service_tier_price_multipliers": {"batch": 0.5},
        "cache_disabled_service_tiers": ("batch",),
        "region_prices": {
            "global": {"in_per_m": 0.057, "cached_in_per_m": 0.057, "out_per_m": 0.339}
        },
        "pricing_source": "https://www.alibabacloud.com/help/en/model-studio/model-pricing",
        "price_note": (
            "Alibaba Cloud Model Studio International (Singapore) list rates "
            "($0.06/$0.36, Global/Beijing $0.057/$0.339). File Batch is 50% off without caching. "
            "Output cap unverified in public table. " + proxy_note
        ),
    }
    models["glm-5.4"] = {
        "label": "GLM-5.4 · Z.ai",
        "vendor": "Z.ai",
        "api_model": "glm-5.4",
        "released_at": "2026-11-23",
        "in_per_m": 1.40,
        "cached_in_per_m": 0.26,
        "cache_storage_per_m_hour": 0.0,
        "out_per_m": 4.40,
        "max_context_tokens": 1_000_000,
        "max_output_tokens": 128_000,
        "cache_mode": "implicit_only",
        "supported_service_tiers": ("standard",),
        "pricing_source": "https://docs.z.ai/guides/overview/pricing",
        "price_note": (
            "Z.ai public metered API rates captured 2026-12-06 (pricing doc modified "
            "2026-12-02); cached input storage is listed as limited-time free. Always-on "
            "thinking mode. Separate Mistral pricing is excluded. "
            "Open weights remain unreleased. " + proxy_note
        ),
    }
    models["amazon-ergo"] = {
        "label": "Amazon Ergo 1.0 · Bedrock",
        "vendor": "Amazon",
        "api_model": "global.amazon.ergo-1.0",
        "region_api_models": {"us": "us.amazon.ergo-1.0"},
        "region_price_multipliers": {"global": 1.0, "us": 1.1},
        "released_at": "2026-12-01",
        "in_per_m": 1.00,
        "cached_in_per_m": 0.03,
        "out_per_m": 3.00,
        "max_context_tokens": 1_048_576,
        "max_output_tokens": 131_072,
        "min_cache_tokens": 1024,
        "cache_write_per_m": 1.25,
        "default_cache_write_ttl": "30m",
        "supported_service_tiers": ("standard", "flex", "batch"),
        "pricing_source": "https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html",
        "price_note": (
            "Amazon Bedrock standard rates ($1.00/$0.03/$3.00, zero data retention; "
            "30m writes modeled at explicit system or tool checkpoints. "
            "US and Global cross-region profiles us.amazon.ergo-1.0 / global.amazon.ergo-1.0; "
            "no single-region endpoint). Turbo mode (~2,200 tok/s on Trainium3SR) is limited "
            "preview with pricing TBA and is excluded. " + proxy_note
        ),
    }
    for key in CLOUD_RELEASE_PROXIES:
        models[key].update(
            pricing_captured_at=(
                "2026-12-06"
                if key in _CAPTURED_20261206
                else "2026-11-25"
                if key in {"hy4", "hy4-flash"}
                else captured_nov22
                if key in _CAPTURED_20261122
                else captured
            ),
            quality=0.5,
            token_efficiency=1.0,
            capabilities=("tools", "ctx_128k", "images", "reasoning"),
        )
    models["amazon-ergo"]["capabilities"] = ("tools", "ctx_128k", "reasoning")
    models["gemini-pro"].update(
        cache_storage_per_m_hour=4.5,
        service_tier_component_multipliers={
            "batch": {"cached_in_per_m": 1.0},
            "flex": {"cached_in_per_m": 1.0},
            "priority": {"cache_storage_per_m_hour": 1.8},
        },
    )
    models["gemini-flash-lite"].update(
        cache_storage_per_m_hour=1.0,
        service_tier_component_multipliers={
            "flex": {"cached_in_per_m": 0.02 / 0.03},
            "priority": {"cached_in_per_m": 0.05 / 0.03},
        },
    )
    models["command-a-03-2025"]["max_output_tokens"] = 8_000
    models["command-r7b-12-2024"]["max_output_tokens"] = 4_000
    holidays = (
        ("2026-01-01", "2026-01-03"),
        ("2026-02-15", "2026-02-23"),
        ("2026-04-04", "2026-04-06"),
        ("2026-05-01", "2026-05-05"),
        ("2026-06-19", "2026-06-21"),
        ("2026-09-25", "2026-09-27"),
        ("2026-10-01", "2026-10-07"),
    )
    for key in ("deepseek-v4-flash", "deepseek-v4-pro"):
        models[key].update(
            max_output_tokens=384_000,
            holiday_date_ranges=holidays,
            holiday_calendar_years=("2026",),
            holiday_calendar_source="https://www.beijing.gov.cn/cs/gncs/zcwj/202603/t20260327_4568275.html",
            price_note="Ordinary-week blend excludes public-holiday variation. An explicit UTC "
            "date/hour or holiday override resolves calendar-specific rates; "
            "unknown calendar years are flagged. Output cap uses decimal K.",
        )
    models["deepseek-v4-pro"]["label"] = "DeepSeek V4 Pro 0813"
    preview.pop("cloud:deepseek-v4-pro", None)
    models["mistral-large-4"].update(
        label="Mistral Large 4",
        in_per_m=0.70,
        cached_in_per_m=0.07,
        out_per_m=2.10,
        pricing_captured_at=captured,
        price_note="Released open weights; current GA API. Historical launch snapshots are "
        "retained for explicit dates. " + proxy_note,
        pricing_history=(
            {
                "effective_at": "2026-10-06",
                "in_per_m": 0.68,
                "cached_in_per_m": 0.07,
                "out_per_m": 2.09,
            },
            {
                "effective_at": "2026-10-20",
                "in_per_m": 1.36,
                "cached_in_per_m": 0.14,
                "out_per_m": 4.18,
            },
            {
                "effective_at": "2026-10-29",
                "in_per_m": 0.70,
                "cached_in_per_m": 0.07,
                "out_per_m": 2.10,
            },
        ),
    )
    models["mistral-large-4"].pop("future_pricing", None)
    preview.pop("cloud:mistral-large-4", None)
