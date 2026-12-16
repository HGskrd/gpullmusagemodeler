"""Infrastructure audience."""

from __future__ import annotations

import re

from data import GPUS, MODELS

# ---------------------------------------------------------------------------
# User-Agent classification
# ---------------------------------------------------------------------------

# User-triggered AI fetchers and scripts: counted, as "agent" visitors.
_AGENT_PATTERNS = (
    ("Claude-User", re.compile(r"Claude-User", re.I)),
    ("ChatGPT-User", re.compile(r"ChatGPT-User", re.I)),
    ("Perplexity-User", re.compile(r"Perplexity-User", re.I)),
    ("MistralAI-User", re.compile(r"MistralAI-User", re.I)),
    ("Gemini", re.compile(r"Google-Gemini|Gemini-User", re.I)),
    ("python-httpx", re.compile(r"python-httpx", re.I)),
    ("python-requests", re.compile(r"python-requests", re.I)),
    ("aiohttp", re.compile(r"aiohttp", re.I)),
    ("curl", re.compile(r"^curl/", re.I)),
    ("node", re.compile(r"node-fetch|undici|axios|node\.js", re.I)),
    ("Go", re.compile(r"Go-http-client", re.I)),
)
# Indexers and link-preview crawlers: not people, not tracked at all.
_CRAWLER_RE = re.compile(
    r"bot\b|bot/|crawler|spider|crawl|slurp|facebookexternalhit|embedly|preview|"
    r"headless|lighthouse|pingdom|uptime|monitor|scrapy|httrack|wget",
    re.I,
)


def classify_user_agent(ua: str) -> dict:
    ua = ua or ""
    for name, pattern in _AGENT_PATTERNS:
        if pattern.search(ua):
            return {"device": "agent", "os": None, "agent": name, "crawler": False}
    if not ua or _CRAWLER_RE.search(ua):
        return {"device": "bot", "os": None, "agent": None, "crawler": True}
    if re.search(r"iPad|Tablet|Android(?!.*Mobile)", ua):
        device = "tablet"
    elif re.search(r"Mobi|iPhone|iPod|Android.*Mobile", ua):
        device = "mobile"
    else:
        device = "desktop"
    if re.search(r"iPhone|iPad|iPod", ua):
        os_name = "iOS"
    elif "Android" in ua:
        os_name = "Android"
    elif "Windows" in ua:
        os_name = "Windows"
    elif "Mac OS X" in ua or "Macintosh" in ua:
        os_name = "macOS"
    elif "CrOS" in ua:
        os_name = "ChromeOS"
    elif "Linux" in ua:
        os_name = "Linux"
    else:
        os_name = None
    return {"device": device, "os": os_name, "agent": None, "crawler": False}


# ---------------------------------------------------------------------------
# Referrer channels (computed at read time so the rules can evolve)
# ---------------------------------------------------------------------------

_CHANNEL_RULES = (
    (
        "AI assistant",
        re.compile(
            r"(^|\.)(chatgpt\.com|openai\.com|claude\.ai|perplexity\.ai|gemini\.google\.com|copilot\.microsoft\.com|chat\.mistral\.ai|kagi\.com/assistant|phind\.com|you\.com)$"
        ),
    ),
    (
        "Search",
        re.compile(
            r"(^|\.)(google\.[a-z.]+|bing\.com|duckduckgo\.com|yahoo\.[a-z.]+|baidu\.com|yandex\.[a-z.]+|ecosia\.org|search\.brave\.com|kagi\.com|startpage\.com|naver\.com)$"
        ),
    ),
    ("Hacker News", re.compile(r"(^|\.)news\.ycombinator\.com$")),
    ("Reddit", re.compile(r"(^|\.)(reddit\.com|redd\.it)$")),
    ("X / Twitter", re.compile(r"(^|\.)(x\.com|twitter\.com|t\.co)$")),
    ("LinkedIn", re.compile(r"(^|\.)(linkedin\.com|lnkd\.in)$")),
    ("GitHub", re.compile(r"(^|\.)github\.(com|io)$")),
    ("Hugging Face", re.compile(r"(^|\.)huggingface\.co$")),
    ("Bluesky / Mastodon", re.compile(r"(^|\.)(bsky\.app|mastodon\.[a-z.]+|fosstodon\.org)$")),
    ("Discord / Slack", re.compile(r"(^|\.)(discord\.com|discordapp\.com|slack\.com)$")),
    ("YouTube", re.compile(r"(^|\.)(youtube\.com|youtu\.be)$")),
)
_UTM_CHANNELS = {
    "linkedin": "LinkedIn",
    "twitter": "X / Twitter",
    "x": "X / Twitter",
    "reddit": "Reddit",
    "hn": "Hacker News",
    "hackernews": "Hacker News",
    "github": "GitHub",
    "newsletter": "Newsletter",
    "email": "Newsletter",
    "chatgpt.com": "AI assistant",
    "perplexity": "AI assistant",
}


def channel_for(visitor: dict) -> str:
    if visitor.get("device") == "agent":
        return "Agent / API"
    utm = (visitor.get("utm_source") or "").lower()
    if utm in _UTM_CHANNELS:
        return _UTM_CHANNELS[utm]
    host = (visitor.get("referrer_host") or "").lower()
    if not host:
        return "Campaign" if utm else "Direct"
    for label, pattern in _CHANNEL_RULES:
        if pattern.search(host):
            return label
    return "Other sites"


# ---------------------------------------------------------------------------
# Catalog classification used by the admin pages
# ---------------------------------------------------------------------------


def gpu_class(key: str) -> str:
    gpu = GPUS[key]
    name = gpu.name
    if key.startswith("MAC_") or re.search(r"DGX Spark|Ryzen AI Max|Jetson", name):
        return "unified"
    if re.search(r"GeForce|Radeon RX|Laptop", name):
        return "consumer"
    if re.search(
        r"RTX PRO|RTX A\d|RTX 6000 Ada|Radeon PRO|Radeon AI PRO|Arc Pro|DGX Station|Blackhole p1",
        name,
    ):
        return "workstation"
    return "datacenter"


def model_kind(model) -> str:
    if getattr(model, "is_asr_model", False):
        return "asr"
    if getattr(model, "is_embedding_model", False):
        return "emb"
    if getattr(model, "is_decision_model", False):
        return "decision"
    return "llm"


def catalog_payload() -> dict:
    return {
        "gpus": {
            key: {
                "name": gpu.name,
                "cls": gpu_class(key),
                "vram": round(gpu.mem / 1e9),
                "vendor": gpu.vendor,
            }
            for key, gpu in GPUS.items()
        },
        "models": {
            key: {
                "name": model.name,
                "kind": model_kind(model),
                "b": round(model.total_params / 1e9, 2),
            }
            for key, model in MODELS.items()
        },
    }
