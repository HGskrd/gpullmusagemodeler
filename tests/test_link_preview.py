"""Link-preview (Open Graph, Twitter Card, canonical URL) and favicon tests."""

from __future__ import annotations

import html as html_lib
import re
import struct
from hashlib import sha256
from urllib.parse import parse_qs, urlsplit

from app_factory import create_test_app


def _extract_meta(doc: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for match in re.finditer(
        r'<meta\s+(?:property|name)="([^"]+)"\s+content="([^"]*)"\s*/?>',
        doc,
    ):
        found[match.group(1)] = html_lib.unescape(match.group(2))
    return found


def _extract_canonical(doc: str) -> str | None:
    match = re.search(r'<link\s+rel="canonical"\s+href="([^"]+)"\s*/?>', doc)
    return html_lib.unescape(match.group(1)) if match else None


def test_home_page_emits_signal_compatible_open_graph_and_twitter_tags():
    client = create_test_app().test_client()
    response = client.get(
        "/?utm_source=signal",
        headers={
            "Host": "gpumodels.gskrd.me",
            "X-Forwarded-Proto": "https",
        },
    )
    assert response.status_code == 200
    body = response.text
    meta = _extract_meta(body)

    assert meta["og:type"] == "website"
    assert meta["og:site_name"] == "GPU/LLM Usage Modeler"
    assert meta["og:title"] == "GPU/LLM Usage Modeler"
    assert len(meta["og:description"]) >= 40
    assert meta["description"] == meta["og:description"]
    assert meta["og:url"] == "https://gpumodels.gskrd.me/"
    assert _extract_canonical(body) == "https://gpumodels.gskrd.me/"
    assert meta["og:image"].startswith("https://gpumodels.gskrd.me/static/og-card.png?v=")
    assert meta["og:image:type"] == "image/png"
    assert meta["og:image:width"] == "1200"
    assert meta["og:image:height"] == "630"
    assert meta["og:image:alt"]
    assert meta["twitter:card"] == "summary_large_image"
    assert meta["twitter:title"] == meta["og:title"]
    assert meta["twitter:description"] == meta["og:description"]
    assert meta["twitter:image"] == meta["og:image"]

    # Meta tags must appear early in <head> so crawlers with byte caps parse them.
    assert body.index('property="og:image"') < 4096

    # The referenced OG image is a valid, versioned 1200x630 PNG under 300 KB.
    parsed_img = urlsplit(meta["og:image"])
    img_resp = client.get(f"{parsed_img.path}?{parsed_img.query}")
    assert img_resp.status_code == 200
    assert img_resp.mimetype == "image/png"
    assert img_resp.data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", img_resp.data[16:24])
    assert (width, height) == (1200, 630)
    assert len(img_resp.data) < 300 * 1024
    expected_v = sha256(img_resp.data).hexdigest()[:16]
    assert parse_qs(parsed_img.query)["v"] == [expected_v]


def test_cf_visitor_and_public_url_produce_https_preview_urls():
    client = create_test_app().test_client()
    cf_resp = client.get(
        "/",
        headers={
            "Host": "gpumodels.gskrd.me",
            "CF-Visitor": '{"scheme":"https"}',
        },
    )
    cf_meta = _extract_meta(cf_resp.text)
    assert cf_meta["og:url"] == "https://gpumodels.gskrd.me/"
    assert cf_meta["og:image"].startswith("https://gpumodels.gskrd.me/static/og-card.png?v=")

    configured_client = create_test_app(PUBLIC_URL="https://gpumodels.gskrd.me/").test_client()
    cfg_resp = configured_client.get("/frontier")
    cfg_meta = _extract_meta(cfg_resp.text)
    assert cfg_meta["og:url"] == "https://gpumodels.gskrd.me/frontier"
    assert cfg_meta["og:image"].startswith("https://gpumodels.gskrd.me/static/og-card.png?v=")


def test_secondary_pages_have_tailored_link_previews():
    client = create_test_app().test_client()
    pages = {
        "/frontier": "Model frontier · GPU/LLM Usage Modeler",
        "/components": "Design system · GPU/LLM Usage Modeler",
        "/explainer": "User guide · GPU/LLM Usage Modeler",
        "/use-cases": "Use cases · GPU/LLM Usage Modeler",
        "/econ/": "Demand & economics · GPU/LLM Usage Modeler",
        "/econ/dashboard": "Executive dashboard · Demand & economics · GPU/LLM Usage Modeler",
    }
    for path, expected_title in pages.items():
        resp = client.get(
            path,
            headers={"Host": "gpumodels.gskrd.me", "X-Forwarded-Proto": "https"},
        )
        assert resp.status_code == 200
        meta = _extract_meta(resp.text)
        assert meta["og:title"] == expected_title
        assert meta["og:url"] == f"https://gpumodels.gskrd.me{path}"
        assert meta["og:image"].startswith("https://gpumodels.gskrd.me/static/og-card.png?v=")


def test_favicon_and_icon_assets_serve_without_setting_visitor_cookie():
    client = create_test_app().test_client()
    for path in ("/favicon.ico", "/static/favicon.svg", "/static/apple-touch-icon.png"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert len(resp.data) > 0
        assert "planner_vid=" not in resp.headers.get("Set-Cookie", "")
