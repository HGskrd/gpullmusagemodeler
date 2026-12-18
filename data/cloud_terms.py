"""Hosted request terms reviewed 2026-12-18, separate from base price capture dates.

Only explicitly listed billing tiers and capabilities qualify. These are first-party
text-token quotes. Modalities gate routing, but media tokenization, tool charges and
reseller/account entitlements still need workload-specific confirmation.
"""

_TERMS_SOURCES = {
    "OpenAI": (
        "https://developers.openai.com/api/docs/pricing.md",
        "https://developers.openai.com/api/docs/guides/prompt-caching",
    ),
    "Anthropic": (
        "https://platform.claude.com/docs/en/about-claude/pricing",
        "https://platform.claude.com/docs/en/models/overview",
        "https://platform.claude.com/docs/en/build-with-claude/prompt-caching",
    ),
    "Google": (
        "https://aistudio.google.com/docs/pricing",
        "https://aistudio.google.com/docs/caching#limitations",
        "https://aistudio.google.com/docs/deprecations",
        "https://aistudio.google.com/docs/changelog#10-08-2026",
    ),
    "Mistral": (
        "https://docs.mistral.ai/models",
        "https://docs.mistral.ai/models/mistral-large-4-0",
        "https://docs.mistral.ai/inference/pricing",
        "https://docs.mistral.ai/inference/batch-processing",
        "https://docs.mistral.ai/inference/regional-inference",
    ),
    "Cohere": ("https://docs.cohere.com/docs/models",),
    "Amazon": (
        "https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html",
        "https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html",
    ),
    "Moonshot AI": (
        "https://platform.kimi.ai/",
        "https://platform.kimi.ai/docs/pricing/chat",
        "https://platform.kimi.ai/docs/pricing/batch",
        "https://platform.kimi.ai/docs/guide/context-caching",
    ),
    "Alibaba": (
        "https://www.alibabacloud.com/help/en/model-studio/model-pricing",
        "https://www.alibabacloud.com/help/en/model-studio/context-cache",
        "https://www.alibabacloud.com/help/en/model-studio/text-generation-model/",
    ),
    "Tencent": (
        "https://cloud.tencent.com/document/product/1823/130051",
        "https://cloud.tencent.com/document/product/1823/130055",
    ),
    "xAI": ("https://docs.grok.com/developers/pricing",),
    "MiniMax": (
        "https://platform.minimax.io/docs/api-reference/text-prompt-caching",
        "https://platform.minimax.io/docs/guides/text-models-matrix",
    ),
    "Z.ai": ("https://docs.z.ai/guides/overview/pricing", "https://docs.z.ai/guides/llm/glm-5.4"),
}
_MODEL_LINKS = {
    "OpenAI": "https://developers.openai.com/api/docs/models/",
    "Google": "https://aistudio.google.com/docs/models/",
    "Mistral": "https://docs.mistral.ai/models/",
    "Cohere": "https://docs.cohere.com/docs/",
    "xAI": "https://docs.grok.com/developers/models/",
}
_MODEL_PAGES = {
    "mistral-medium": "mistral-medium-3-5-26-04",
    "mistral-large": "mistral-large-3-25-12",
    "mistral-small": "mistral-small-4-0-26-03",
    "mistral-large-2": "mistral-large-2-1-24-11",
    "mistral-large-4": "mistral-large-4-0",
    "codestral-2501": "codestral-25-08",
    "command-a-03-2025": "command-a",
    "command-r7b-12-2024": "command-r7b",
}
_VISION_REASONING = ("tools", "ctx_128k", "images", "reasoning")


def apply_hosted_terms(models: dict) -> None:
    for key, row in models.items():
        vendor = row["vendor"]
        sources = _TERMS_SOURCES.get(vendor, (row["pricing_source"],))
        if vendor in _MODEL_LINKS:
            sources = (*sources, _MODEL_LINKS[vendor] + _MODEL_PAGES.get(key, row["api_model"]))
        row.update(terms_reviewed_at="2026-12-18", terms_sources=tuple(dict.fromkeys(sources)))
        if vendor == "OpenAI":
            row.update(
                capabilities=_VISION_REASONING,
                min_cache_tokens=1024,
                automatic_cache_writes=True,
                region_price_multipliers={"regional": 1.1},
            )
            if key in {"gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"}:
                tiers = {"fast": 2.0, "batch": 0.5, "flex": 0.5}
                if key == "gpt-6-astra":
                    tiers["ultrafast"] = 6.0
                row.update(
                    supported_service_tiers=("standard", *tiers),
                    service_tier_price_multipliers=tiers,
                )
        elif vendor == "Anthropic":
            tiers = {"batch": 0.5}
            if key in {"claude-opus", "claude-opus-5.5", "claude-fable-5.2"}:
                tiers["fast"] = 2.0
            row.update(
                capabilities=_VISION_REASONING,
                min_cache_tokens={"claude-haiku": 4096, "claude-sonnet": 1024}.get(key, 512),
                supported_service_tiers=("standard", *tiers),
                service_tier_price_multipliers=tiers,
                region_price_multipliers={"global": 1.0}
                if key == "claude-haiku"
                else {"global": 1.0, "us": 1.1},
            )
        elif vendor == "Google":
            row.update(
                capabilities=(*_VISION_REASONING, "audio"),
                min_cache_tokens=4096,
                supported_service_tiers=("standard", "batch", "flex", "priority"),
                service_tier_price_multipliers={"batch": 0.5, "flex": 0.5, "priority": 1.8},
            )
            if key.startswith("gemini-4-"):
                row.update(
                    cache_recompute_tokens=2050,
                    cache_write_exempt_tiers=("batch",),
                    pricing_history=(
                        {
                            "effective_at": "2027-01-12",
                            "automatic_cache_writes": True,
                            "default_cache_write_ttl": "5m",
                            "cache_write_per_m": 1.25 * row.get("future_pricing", row)["in_per_m"],
                        },
                    ),
                )
            else:
                # Gemini 3 documents independent input and output limits.
                row.update(
                    max_input_tokens=1_048_576,
                    max_output_tokens=65_536,
                    separate_input_output_limits=True,
                )
        elif vendor == "Mistral":
            row.update(
                supported_service_tiers=("standard", "batch"),
                service_tier_price_multipliers={"batch": 0.5},
                region_price_multipliers={"global": 1.0, "regional": 1.1, "us": 1.1, "eu": 1.1},
            )
            if key == "mistral-large-4":
                row["capabilities"] = _VISION_REASONING
        elif vendor == "Alibaba":
            row.update(
                min_cache_tokens=1024,
                region_price_multipliers={"international": 1.0, "singapore": 1.0},
                region_aliases={"beijing": "global"},
                implicit_cache_price_unverified=True,
            )
            row["price_note"] += (
                " Model Studio excludes Qwen4 from generic cache ratios. Budget full input "
                "for unconfirmed reads. Unpriced writes need a policy rate."
            )
        row.setdefault("supported_service_tiers", ("standard",))
