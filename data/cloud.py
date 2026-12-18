"""Cloud model pricing and corporate gateway presets."""

from .cloud_releases_202611 import CLOUD_RELEASE_PROXIES, apply_cloud_release_updates
from .cloud_terms import apply_hosted_terms
from .hardware import PREVIEW_ASSUMPTIONS
from .quality import AA_MODEL_METRICS, aa_intelligence_to_quality, aa_output_tokens_to_efficiency

CLOUD_PRICING_CAPTURED_AT = "2026-09-21"
CLOUD_PRICING_SOURCES = {
    "OpenAI": "https://developers.openai.com/api/docs/pricing.md",
    "Anthropic": "https://platform.claude.com/docs/en/about-claude/pricing",
    "Google": "https://aistudio.google.com/docs/pricing",
    "Mistral": "https://docs.mistral.ai/inference/pricing",
    "xAI": "https://docs.grok.com/developers/pricing",
    "DeepSeek": "https://api-docs.deepseek.com/quick_start/pricing/",
    "Moonshot AI": "https://platform.kimi.ai/docs/pricing/chat",
    "Cohere": "https://cohere.com/pricing",
}
CLOUD_MODELS = {
    "gpt-6-astra": {
        "label": "GPT-6 Astra",
        "vendor": "OpenAI",
        "api_model": "gpt-6-astra",
        "in_per_m": 10.00,
        "cached_in_per_m": 1.00,
        "cache_write_per_m": 12.50,
        "out_per_m": 50.00,
        "long_context_threshold_tokens": 272_000,
        "long_context_in_per_m": 20.00,
        "long_context_cached_in_per_m": 2.00,
        "long_context_cache_write_per_m": 25.00,
        "long_context_out_per_m": 75.00,
        "max_context_tokens": 1_050_000,
        "max_output_tokens": 128_000,
        "released_at": "2026-09-09",
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "gpt-5.6-sol": {
        "label": "GPT-5.6 Sol",
        "vendor": "OpenAI",
        "api_model": "gpt-5.6-sol",
        "in_per_m": 4.00,
        "cached_in_per_m": 0.40,
        "cache_write_per_m": 5.00,
        "out_per_m": 20.00,
        "long_context_threshold_tokens": 272_000,
        "long_context_in_per_m": 8.00,
        "long_context_cached_in_per_m": 0.80,
        "long_context_cache_write_per_m": 10.00,
        "long_context_out_per_m": 30.00,
        "max_context_tokens": 1_050_000,
        "price_note": "Promotional rates published through at least 2026-11-21.",
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "gpt-5.6-terra": {
        "label": "GPT-5.6 Terra",
        "vendor": "OpenAI",
        "api_model": "gpt-5.6-terra",
        "in_per_m": 2.00,
        "cached_in_per_m": 0.20,
        "cache_write_per_m": 2.50,
        "out_per_m": 12.00,
        "long_context_threshold_tokens": 272_000,
        "long_context_in_per_m": 4.00,
        "long_context_cached_in_per_m": 0.40,
        "long_context_cache_write_per_m": 5.00,
        "long_context_out_per_m": 18.00,
        "max_context_tokens": 1_050_000,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "gpt-5.6-luna": {
        "label": "GPT-5.6 Luna",
        "vendor": "OpenAI",
        "api_model": "gpt-5.6-luna",
        "in_per_m": 0.20,
        "cached_in_per_m": 0.02,
        "cache_write_per_m": 0.25,
        "out_per_m": 1.20,
        "long_context_threshold_tokens": 272_000,
        "long_context_in_per_m": 0.40,
        "long_context_cached_in_per_m": 0.04,
        "long_context_cache_write_per_m": 0.50,
        "long_context_out_per_m": 1.80,
        "max_context_tokens": 1_050_000,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "claude-fable": {
        "label": "Claude Fable 5.1",
        "vendor": "Anthropic",
        "api_model": "claude-fable-5-1",
        "in_per_m": 10.00,
        "cached_in_per_m": 0.25,
        "cache_write_per_m": 12.50,
        "cache_write_1h_per_m": 20.00,
        "out_per_m": 50.00,
        "max_context_tokens": 1_000_000,
        "max_output_tokens": 128_000,
        "released_at": "2026-09-01",
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "claude-opus": {
        "label": "Claude Opus 5",
        "vendor": "Anthropic",
        "api_model": "claude-opus-5",
        "max_output_tokens": 128_000,
        "in_per_m": 5.00,
        "cached_in_per_m": 0.50,
        "cache_write_per_m": 6.25,
        "cache_write_1h_per_m": 10.00,
        "out_per_m": 25.00,
        "max_context_tokens": 1_000_000,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "claude-sonnet": {
        "label": "Claude Sonnet 5",
        "vendor": "Anthropic",
        "api_model": "claude-sonnet-5",
        "max_output_tokens": 128_000,
        "in_per_m": 2.00,
        "cached_in_per_m": 0.20,
        "cache_write_per_m": 2.50,
        "cache_write_1h_per_m": 4.00,
        "out_per_m": 10.00,
        "max_context_tokens": 1_000_000,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "claude-haiku": {
        "label": "Claude Haiku 4.5",
        "vendor": "Anthropic",
        "api_model": "claude-haiku-4-5",
        "max_output_tokens": 64_000,
        "in_per_m": 1.00,
        "cached_in_per_m": 0.10,
        "cache_write_per_m": 1.25,
        "cache_write_1h_per_m": 2.00,
        "out_per_m": 5.00,
        "max_context_tokens": 200_000,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "gemini-pro": {
        "label": "Gemini 3.1 Pro Preview",
        "vendor": "Google",
        "api_model": "gemini-3.1-pro-preview",
        "in_per_m": 2.00,
        "cached_in_per_m": 0.20,
        "out_per_m": 12.00,
        "long_context_threshold_tokens": 200_000,
        "long_context_in_per_m": 4.00,
        "long_context_cached_in_per_m": 0.40,
        "long_context_out_per_m": 18.00,
        "price_note": "Standard <=200k-token request; long-context requests use $4/$0.40/$18.",
        "max_context_tokens": 1_048_576,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "gemini-flash": {
        "label": "Gemini 3.6 Flash",
        "vendor": "Google",
        "api_model": "gemini-3.6-flash",
        "in_per_m": 0.75,
        "cached_in_per_m": 0.075,
        "cache_storage_per_m_hour": 0.50,
        "out_per_m": 3.75,
        "price_note": "Promotional rates through 2026-12-31; published 2027 rates are $1.50/$0.15/$7.50 and $1.00 per MTok-hour storage.",
        "future_pricing": {
            "effective_at": "2027-01-01",
            "in_per_m": 1.50,
            "cached_in_per_m": 0.15,
            "cache_storage_per_m_hour": 1.00,
            "out_per_m": 7.50,
        },
        "max_context_tokens": 1_048_576,
        "max_output_tokens": 65_536,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "gemini-3.7-flash": {
        "label": "Gemini 3.7 Flash",
        "vendor": "Google",
        "api_model": "gemini-3.7-flash",
        "legacy": True,
        "redirect_at": "2026-10-08",
        "redirect_to": "gemini-3.8-flash",
        "in_per_m": 0.75,
        "cached_in_per_m": 0.075,
        "cache_storage_per_m_hour": 0.50,
        "out_per_m": 3.75,
        "price_note": "Promotional rates through 2026-12-31.",
        "future_pricing": {
            "effective_at": "2027-01-01",
            "in_per_m": 1.50,
            "cached_in_per_m": 0.15,
            "cache_storage_per_m_hour": 1.00,
            "out_per_m": 7.50,
        },
        "max_context_tokens": 1_048_576,
        "max_output_tokens": 65_536,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "gemini-3.8-flash": {
        "label": "Gemini 3.8 Flash",
        "vendor": "Google",
        "api_model": "gemini-3.8-flash",
        "in_per_m": 0.75,
        "cached_in_per_m": 0.075,
        "cache_storage_per_m_hour": 0.50,
        "out_per_m": 3.75,
        "price_note": "Promotional rates through 2026-12-31; published 2027 rates are $1.50/$0.15/$7.50 and $1.00 per MTok-hour storage.",
        "future_pricing": {
            "effective_at": "2027-01-01",
            "in_per_m": 1.50,
            "cached_in_per_m": 0.15,
            "cache_storage_per_m_hour": 1.00,
            "out_per_m": 7.50,
        },
        "max_context_tokens": 1_048_576,
        "max_output_tokens": 65_536,
        "released_at": "2026-09-02",
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "gemini-flash-lite": {
        "label": "Gemini 3.5 Flash-Lite",
        "vendor": "Google",
        "api_model": "gemini-3.5-flash-lite",
        "in_per_m": 0.30,
        "cached_in_per_m": 0.03,
        "out_per_m": 2.50,
        "max_context_tokens": 1_048_576,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "mistral-medium": {
        "label": "Mistral Medium 3.5",
        "vendor": "Mistral",
        "api_model": "mistral-medium-latest",
        "max_context_tokens": 256_000,
        "capabilities": ("tools", "ctx_128k", "images", "reasoning"),
        "retired_at": "2027-04-30",
        "price_note": "Deprecated API. Historical list prices are retained until retirement on 2027-04-30.",
        "in_per_m": 1.50,
        "cached_in_per_m": 0.15,
        "out_per_m": 7.50,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "mistral-large": {
        "label": "Mistral Large 3",
        "vendor": "Mistral",
        "api_model": "mistral-large-2512",
        "max_context_tokens": 256_000,
        "capabilities": ("tools", "ctx_128k", "images"),
        "retired_at": "2027-04-30",
        "price_note": "Deprecated API. Historical list prices are retained until retirement on 2027-04-30.",
        "in_per_m": 0.50,
        "cached_in_per_m": 0.05,
        "out_per_m": 1.50,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "mistral-small": {
        "label": "Mistral Small 4",
        "vendor": "Mistral",
        "api_model": "mistral-small-2603",
        "max_context_tokens": 256_000,
        "capabilities": ("tools", "ctx_128k", "images", "reasoning"),
        "price_note": "Small 4 has no published cached rate in the model table. Budget full input unless a contracted cached rate is supplied.",
        "in_per_m": 0.15,
        "cached_in_per_m": 0.15,
        "out_per_m": 0.60,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    # Compatibility-only API row retained for imported policies and presets.
    "mistral-large-2": {
        "label": "Mistral Large 2 (legacy)",
        "vendor": "Mistral",
        "api_model": "mistral-large-2411",
        "max_context_tokens": 128_000,
        "capabilities": (
            "tools",
            "ctx_128k",
        ),
        "retired_at": "2026-05-31",
        "price_note": "Deprecated API. Historical list prices are retained until retirement on 2026-05-31.",
        "in_per_m": 2.00,
        "cached_in_per_m": 0.20,
        "out_per_m": 6.00,
        "legacy": True,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "codestral-2501": {
        "label": "Codestral",
        "vendor": "Mistral",
        "api_model": "codestral-2508",
        "max_context_tokens": 128_000,
        "capabilities": (
            "tools",
            "ctx_128k",
        ),
        "retired_at": "2026-12-31",
        "price_note": "Deprecated API. Historical list prices are retained until retirement on 2026-12-31.",
        "in_per_m": 0.30,
        "cached_in_per_m": 0.03,
        "out_per_m": 0.90,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "grok-4.6": {
        "label": "Grok 4.6",
        "vendor": "xAI",
        "api_model": "grok-4.6",
        "capabilities": ("tools", "ctx_128k", "images", "reasoning"),
        "supported_service_tiers": ("standard", "batch"),
        "service_tier_price_multipliers": {"batch": 0.8},
        "region_price_multipliers": {"us": 1.1},
        "in_per_m": 2.00,
        "cached_in_per_m": 0.50,
        "out_per_m": 6.00,
        "long_context_threshold_tokens": 200_000,
        "long_context_threshold_inclusive": True,
        "long_context_in_per_m": 4.00,
        "long_context_cached_in_per_m": 1.00,
        "long_context_out_per_m": 12.00,
        "max_context_tokens": 500_000,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "deepseek-v4-flash": {
        "label": "DeepSeek V4.1 Flash 1214",
        "released_at": "2026-10-17",
        "vendor": "DeepSeek",
        "api_model": "deepseek-flash",
        "capabilities": ("tools", "ctx_128k", "images", "reasoning"),
        "in_per_m": 0.18125,
        "cached_in_per_m": 0.003625,
        "out_per_m": 0.725,
        "peak_in_per_m": 0.30,
        "peak_cached_in_per_m": 0.006,
        "peak_out_per_m": 1.20,
        "off_peak_in_per_m": 0.15,
        "off_peak_cached_in_per_m": 0.003,
        "off_peak_out_per_m": 0.60,
        "peak_schedule_utc": (
            (0, 1, 4),
            (0, 6, 10),
            (1, 1, 4),
            (1, 6, 10),
            (2, 1, 4),
            (2, 6, 10),
            (3, 1, 4),
            (3, 6, 10),
            (4, 1, 4),
            (4, 6, 10),
        ),
        "max_context_tokens": 1_000_000,
        "price_note": "Base fields are the deterministic weekly blend of 35 peak and 133 off-peak UTC hours; explicit UTC weekday/hour workload fields select the published schedule.",
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "deepseek-v4-pro": {
        "label": "DeepSeek V4 Pro Preview",
        "vendor": "DeepSeek",
        "api_model": "deepseek-v4-pro",
        "capabilities": ("tools", "ctx_128k", "reasoning"),
        "in_per_m": 0.7975,
        "cached_in_per_m": 0.026583333333333334,
        "out_per_m": 2.3925,
        "peak_in_per_m": 1.32,
        "peak_cached_in_per_m": 0.044,
        "peak_out_per_m": 3.96,
        "off_peak_in_per_m": 0.66,
        "off_peak_cached_in_per_m": 0.022,
        "off_peak_out_per_m": 1.98,
        "peak_schedule_utc": (
            (0, 1, 4),
            (0, 6, 10),
            (1, 1, 4),
            (1, 6, 10),
            (2, 1, 4),
            (2, 6, 10),
            (3, 1, 4),
            (3, 6, 10),
            (4, 1, 4),
            (4, 6, 10),
        ),
        "max_context_tokens": 1_000_000,
        "quality": 0.5,
        "token_efficiency": 1.0,
    },
    "kimi-k3": {
        "label": "Kimi K3",
        "vendor": "Moonshot AI",
        "api_model": "kimi-k3",
        "supported_service_tiers": ("standard", "batch"),
        "service_tier_price_multipliers": {"batch": 0.6},
        "default_cache_write_ttl": "5m",
        "cache_write_per_m": 3.00,
        "cache_write_1h_per_m": 6.00,
        "automatic_cache_writes": True,
        "in_per_m": 3.00,
        "cached_in_per_m": 0.30,
        "out_per_m": 15.00,
        "quality": 0.5,
        "token_efficiency": 1.0,
        "max_context_tokens": 1_048_576,
        "capabilities": ("tools", "ctx_128k", "images", "reasoning"),
    },
    "command-a-03-2025": {
        "label": "Command A 03-2025",
        "vendor": "Cohere",
        "api_model": "command-a-03-2025",
        "capabilities": ("tools", "ctx_128k"),
        "in_per_m": 2.50,
        "cached_in_per_m": 2.50,
        "out_per_m": 10.00,
        "quality": 0.5,
        "token_efficiency": 1.0,
        "max_context_tokens": 256_000,
    },
    "command-r7b-12-2024": {
        "label": "Command R7B 12-2024",
        "vendor": "Cohere",
        "api_model": "command-r7b-12-2024",
        "capabilities": ("tools", "ctx_128k"),
        "in_per_m": 0.0375,
        "cached_in_per_m": 0.0375,
        "out_per_m": 0.15,
        "quality": 0.5,
        "token_efficiency": 1.0,
        "max_context_tokens": 128_000,
    },
}

# New releases carry their own dated provenance; older rows retain their snapshot.
CLOUD_MODELS.update(
    {
        "claude-opus-5.5": {
            "label": "Claude Opus 5.5",
            "vendor": "Anthropic",
            "api_model": "claude-opus-5-5",
            "in_per_m": 4,
            "cached_in_per_m": 0.2,
            "cache_write_per_m": 5.0,
            "cache_write_1h_per_m": 8,
            "out_per_m": 20,
            "max_context_tokens": 1000000,
            "max_output_tokens": 128000,
            "released_at": "2026-09-22",
            "pricing_captured_at": "2026-10-17",
            "pricing_source": "https://www.anthropic.com/claude-opus-5-5",
            "quality": 0.5,
            "token_efficiency": 1.0,
            "price_note": "Quality and token efficiency retain a conservative predecessor-family proxy; pricing is current published list pricing.",
        },
        "claude-sonnet-5.5": {
            "label": "Claude Sonnet 5.5",
            "vendor": "Anthropic",
            "api_model": "claude-sonnet-5-5",
            "in_per_m": 2,
            "cached_in_per_m": 0.1,
            "cache_write_per_m": 2.5,
            "cache_write_1h_per_m": 4,
            "out_per_m": 10,
            "max_context_tokens": 1000000,
            "max_output_tokens": 128000,
            "released_at": "2026-09-28",
            "pricing_captured_at": "2026-10-17",
            "pricing_source": "https://www.anthropic.com/claude-sonnet-5-5",
            "quality": 0.5,
            "token_efficiency": 1.0,
            "price_note": "Quality and token efficiency retain a conservative predecessor-family proxy; pricing is current published list pricing.",
        },
        "claude-haiku-5.5": {
            "label": "Claude Haiku 5.5",
            "vendor": "Anthropic",
            "api_model": "claude-haiku-5-5",
            "in_per_m": 0.1,
            "cached_in_per_m": 0.01,
            "cache_write_per_m": 0.125,
            "cache_write_1h_per_m": 0.2,
            "out_per_m": 0.5,
            "max_context_tokens": 1000000,
            "max_output_tokens": 128000,
            "released_at": "2026-10-07",
            "pricing_captured_at": "2026-10-17",
            "pricing_source": "https://www.anthropic.com/claude-haiku-5-5",
            "quality": 0.5,
            "token_efficiency": 1.0,
            "price_note": "Quality and token efficiency retain a conservative predecessor-family proxy; pricing is current published list pricing.",
            "long_context_threshold_tokens": 100000,
            "long_context_in_per_m": 0.5,
            "long_context_cached_in_per_m": 0.05,
            "long_context_cache_write_per_m": 0.625,
            "long_context_cache_write_1h_per_m": 1.0,
            "long_context_out_per_m": 2.5,
        },
        "mistral-large-4": {
            "label": "Mistral Large 4 Preview",
            "vendor": "Mistral",
            "api_model": "mistral-large-4",
            "in_per_m": 0.68,
            "cached_in_per_m": 0.07,
            "out_per_m": 2.09,
            "max_context_tokens": 1000000,
            "released_at": "2026-10-06",
            "pricing_captured_at": "2026-10-17",
            "pricing_source": "https://docs.mistral.ai/models/mistral-large-4-0",
            "price_note": "Public API preview; weights pending. Launch promotion: 50% off for two weeks from October 6. Standard input/cached/output prices are $1.36/$0.14/$4.18 per million; recheck after October 20. Quality/verbosity is an explicit Large 3 family proxy.",
            "quality": 0.5,
            "token_efficiency": 1.0,
        },
    }
)

for _variant, _input, _cached, _output in (
    ("Flash", 0.21, 0.025, 0.60),
    ("Nano", 0.105, 0.0125, 0.30),
):
    _key = f"mistral-5-{_variant.lower()}"
    _source = f"https://docs.mistral.ai/models/{_key}"
    _note = (
        "Public preview rates. The API accepts 1,000,000 tokens. The open checkpoint "
        "supports 1,048,576 positions. Quality uses the model card's Max reasoning "
        "score. Token efficiency uses the neutral baseline."
    )
    CLOUD_MODELS[_key] = {
        "label": f"Mistral 5 {_variant} Preview",
        "vendor": "Mistral",
        "api_model": _key,
        "released_at": "2026-12-17",
        "pricing_captured_at": "2026-12-17",
        "pricing_source": _source,
        "price_note": _note,
        "in_per_m": _input,
        "cached_in_per_m": _cached,
        "out_per_m": _output,
        "max_context_tokens": 1_000_000,
        "max_input_tokens": 1_000_000,
        "max_output_tokens": 256_000,
        "capabilities": ("tools", "ctx_128k", "images", "reasoning"),
    }
    PREVIEW_ASSUMPTIONS[f"cloud:{_key}"] = {
        "captured_at": "2026-12-17",
        "status": "Public API preview with open weights",
        "source": _source,
        "assumptions": (_note,),
    }

for _cloud in CLOUD_MODELS.values():
    _pricing_source = CLOUD_PRICING_SOURCES.get(str(_cloud["vendor"]))
    if _pricing_source:
        _cloud.setdefault("pricing_source", _pricing_source)
        _cloud.setdefault("pricing_captured_at", CLOUD_PRICING_CAPTURED_AT)

AA_CLOUD_METRICS: dict[str, tuple[float, float]] = {
    "gpt-6-astra": (59.0, 80.0),  # Frontier-bound proxy pending a directly comparable AA row.
    "gpt-5.6-sol": (51.0, 80.0),  # Frontier-bound proxy pending a directly comparable AA row.
    "gpt-5.6-terra": (47.0, 70.0),  # GPT-5.4-class proxy pending a directly comparable AA row.
    "gpt-5.6-luna": (42.0, 65.0),  # Efficient frontier proxy pending a directly comparable AA row.
    "claude-fable": (54.0, 80.0),  # Frontier-bound proxy pending a directly comparable AA row.
    "claude-opus": (51.0, 72.0),  # Opus 4.7-class proxy pending a direct Opus 4.8 row.
    "claude-sonnet": (49.0, 55.0),  # Sonnet 4.6-class proxy pending a direct Sonnet 5 row.
    "claude-haiku": (37.0, 87.0),  # Proxy from Claude 4.5 Haiku (Reasoning).
    "gemini-pro": (51.0, 55.0),  # Preview benchmark proxy pending a stable AA row.
    "gemini-flash": (47.0, 30.0),  # Gemini 3-family proxy pending a direct 3.5 Flash row.
    "gemini-3.7-flash": (48.0, 30.0),  # Family proxy pending a direct AA row.
    "gemini-3.8-flash": (49.0, 30.0),  # Family proxy pending a direct AA row.
    "gemini-flash-lite": (35.0, 36.0),  # Compact Gemini 3-family proxy.
    "mistral-medium": (39.0, 90.0),  # Mistral Medium 3.5.
    "mistral-large": (37.0, 60.0),  # Mistral Large 3 family proxy pending a direct row.
    "mistral-5-flash": AA_MODEL_METRICS["mistral-5-flash"],
    "mistral-5-nano": AA_MODEL_METRICS["mistral-5-nano"],
    "mistral-small": (31.0, 35.0),  # Size-class proxy pending a direct Mistral Small 4 row.
    "mistral-large-2": (15.0, 2.6),  # Compatibility anchor for imported legacy policies.
    "codestral-2501": (
        20.0,
        10.0,
    ),  # Coding-model proxy; API alias now points to current Codestral.
    "grok-4.6": (51.0, 30.0),  # Frontier-family proxy pending a direct AA row.
    "deepseek-v4-flash": (42.0, 30.0),  # V4 launch-benchmark proxy pending a direct AA row.
    "deepseek-v4-pro": (49.0, 60.0),  # V4 launch-benchmark proxy pending a direct AA row.
    "kimi-k3": (57.0, 130.0),  # Direct Artificial Analysis K3 reasoning row.
    "command-a-03-2025": (
        32.0,
        70.0,
    ),  # Conservative proxy until AA publishes a directly comparable Command A row.
    "command-r7b-12-2024": (
        12.0,
        8.3,
    ),  # Size-class proxy from compact open instruction models; no AA row found.
}

# Conservative predecessor-family proxies, not new AA measurements.
AA_CLOUD_METRICS.update(
    {
        "claude-opus-5.5": AA_CLOUD_METRICS["claude-opus"],
        "claude-sonnet-5.5": AA_CLOUD_METRICS["claude-sonnet"],
        "claude-haiku-5.5": AA_CLOUD_METRICS["claude-haiku"],
        "mistral-large-4": AA_CLOUD_METRICS["mistral-large"],
    }
)

for _k, (_score, _verbosity_m) in AA_CLOUD_METRICS.items():
    if _k in CLOUD_MODELS:
        CLOUD_MODELS[_k]["quality"] = aa_intelligence_to_quality(_score)
        CLOUD_MODELS[_k]["token_efficiency"] = aa_output_tokens_to_efficiency(_verbosity_m)

# New identities retain explicit predecessor/deployment-class quality proxies.
for _new_key, _parent_key in CLOUD_RELEASE_PROXIES.items():
    AA_CLOUD_METRICS[_new_key] = AA_CLOUD_METRICS[_parent_key]


def cloud_models_missing_quality_anchors() -> list[str]:
    """Cloud/API models lacking an AA_CLOUD_METRICS row (same silent-0.5 failure mode)."""
    return sorted(key for key in CLOUD_MODELS if key not in AA_CLOUD_METRICS)


# Vertex availability matrix: GCP regions where each cloud-model family is
# served today. Models not on Vertex Europe (e.g. OpenAI via Azure, DeepSeek)
# have an empty tuple and no grid-intensity estimate. Regions are enriched
# onto CLOUD_MODELS at the bottom of the file, after the carbon-intensity
# tables and helpers are defined.
_GEMINI_PRO_ZONES = (
    "europe-west1",
    "europe-west4",
    "europe-west8",
    "europe-west9",
    "europe-central2",
    "europe-north1",
    "europe-southwest1",
)
_GEMINI_FLASH_ZONES = _GEMINI_PRO_ZONES + ("europe-west2", "europe-west3")
_CLAUDE_ZONES = ("europe-west1",)
_MISTRAL_ZONES = ("europe-west4",)

CLOUD_MODEL_ZONES: dict[str, tuple[str, ...]] = {
    "gpt-6-astra": (),
    "gpt-5.6-sol": (),
    "gpt-5.6-terra": (),
    "gpt-5.6-luna": (),
    "claude-fable": _CLAUDE_ZONES,
    "claude-opus": _CLAUDE_ZONES,
    "claude-sonnet": _CLAUDE_ZONES,
    "claude-haiku": _CLAUDE_ZONES,
    "gemini-pro": _GEMINI_PRO_ZONES,
    "gemini-flash": _GEMINI_FLASH_ZONES,
    "gemini-3.7-flash": _GEMINI_FLASH_ZONES,
    "gemini-3.8-flash": _GEMINI_FLASH_ZONES,
    "gemini-flash-lite": _GEMINI_PRO_ZONES,
    "mistral-medium": _MISTRAL_ZONES,
    "mistral-large": _MISTRAL_ZONES,
    "mistral-small": _MISTRAL_ZONES,
    "mistral-large-2": _MISTRAL_ZONES,
    "codestral-2501": _MISTRAL_ZONES,
    "grok-4.6": (),
    "deepseek-v4-flash": (),
    "deepseek-v4-pro": (),
    "kimi-k3": (),
    "command-a-03-2025": (),
    "command-r7b-12-2024": (),
}

# Steepness of the quality/difficulty sigmoid used by success_rate(). k=10 gives a
# ~0.1-quality-edge → ~73% success and a 0.2 edge → ~88%. Tune if calibration demands.

CORPO_CLOUD_PRESETS = {
    "current": {
        "label": "Current corpo gateway (Gemini + Mistral)",
        "models": (
            "gemini-flash-lite",
            "gemini-flash",
            "gemini-3.8-flash",
            "gemini-pro",
            "codestral-2501",
            "mistral-medium",
            "mistral-large",
            "mistral-small",
        ),
    },
    "advocated": {
        "label": "Advocated · + Anthropic on Vertex EU",
        "models": (
            "gemini-flash-lite",
            "gemini-flash",
            "gemini-3.8-flash",
            "gemini-pro",
            "codestral-2501",
            "mistral-medium",
            "mistral-large",
            "mistral-small",
            "claude-haiku",
            "claude-sonnet",
            "claude-opus",
        ),
    },
    "with_cohere": {
        "label": "Current + Cohere",
        "models": (
            "gemini-flash-lite",
            "gemini-flash",
            "gemini-3.8-flash",
            "gemini-pro",
            "codestral-2501",
            "mistral-medium",
            "mistral-large",
            "mistral-small",
            "command-r7b-12-2024",
            "command-a-03-2025",
        ),
    },
    "with_kimi": {
        "label": "Current + Kimi K3 API",
        "models": (
            "gemini-flash-lite",
            "gemini-flash",
            "gemini-3.8-flash",
            "gemini-pro",
            "codestral-2501",
            "mistral-medium",
            "mistral-large",
            "mistral-small",
            "kimi-k3",
        ),
    },
}
CORPO_CLOUD_PRESETS["october_2026"] = {
    "label": "Recent API releases · October 2026",
    "models": (
        "claude-opus-5.5",
        "claude-sonnet-5.5",
        "claude-haiku-5.5",
        "mistral-large-4",
        "deepseek-v4-flash",
    ),
}

CORPO_CLOUD_DEFAULT = "current"


PREVIEW_ASSUMPTIONS["cloud:mistral-large-4"] = {
    "captured_at": "2026-10-17",
    "status": "public API preview; weights pending",
    "source": "https://docs.mistral.ai/models/mistral-large-4-0",
    "assumptions": (
        "1M served context; architecture geometry is not invented for local deployment",
        "launch promotion is time-limited; the row includes standard successor pricing",
        "quality and verbosity retain a conservative Large 3 family proxy",
    ),
}
CLOUD_MODELS["mistral-large-4"]["future_pricing"] = {
    "effective_at": "2026-10-20",
    "in_per_m": 1.36,
    "cached_in_per_m": 0.14,
    "out_per_m": 4.18,
}

apply_cloud_release_updates(CLOUD_MODELS, PREVIEW_ASSUMPTIONS)
for _new_key, _parent_key in CLOUD_RELEASE_PROXIES.items():
    CLOUD_MODELS[_new_key]["quality"] = CLOUD_MODELS[_parent_key]["quality"]
    CLOUD_MODELS[_new_key]["token_efficiency"] = CLOUD_MODELS[_parent_key]["token_efficiency"]
CORPO_CLOUD_PRESETS["november_2026"] = {
    "label": "Recent API releases · November 2026",
    "models": (
        *(k for k in CLOUD_RELEASE_PROXIES if not CLOUD_MODELS[k].get("legacy")),
        "mistral-large-4",
    ),
}
CORPO_CLOUD_PRESETS["mistral_5"] = {
    "label": "Mistral 5 Preview",
    "models": ("mistral-5-flash", "mistral-5-nano"),
}


apply_hosted_terms(CLOUD_MODELS)
