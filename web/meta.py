"""Link-preview (Open Graph, Twitter Card, canonical URL) metadata and favicon."""

from __future__ import annotations

import json
from dataclasses import dataclass

from flask import Flask, current_app, request, url_for

DEFAULT_SITE_NAME = "GPU/LLM Usage Modeler"
DEFAULT_TITLE = "GPU/LLM Usage Modeler"
DEFAULT_DESCRIPTION = (
    "Roofline planner for LLM, embedding & ASR serving — estimate GPU memory fit, "
    "continuous-batching throughput, latency Pareto curves, and deployment economics."
)
DEFAULT_IMAGE_FILENAME = "og-card.png"
DEFAULT_IMAGE_WIDTH = 1200
DEFAULT_IMAGE_HEIGHT = 630
DEFAULT_IMAGE_ALT = (
    "GPU/LLM Usage Modeler — warm-paper editorial card displaying a User Pareto chart "
    "of tok/s per user vs concurrent users with continuous-batching curves and KV-cache limits."
)


@dataclass(frozen=True)
class LinkPreviewMeta:
    site_name: str
    title: str
    description: str
    url: str
    image_url: str
    image_type: str
    image_width: int
    image_height: int
    image_alt: str


def _forwarded_https() -> bool:
    forwarded_proto = request.headers.get("X-Forwarded-Proto", "")
    if forwarded_proto:
        first_proto = forwarded_proto.split(",", 1)[0].strip().lower()
        if first_proto == "https":
            return True
    cf_visitor = request.headers.get("CF-Visitor", "")
    if cf_visitor:
        try:
            parsed = json.loads(cf_visitor)
            if isinstance(parsed, dict) and str(parsed.get("scheme", "")).lower() == "https":
                return True
        except ValueError:
            pass
    return False


def public_origin() -> str:
    """Return the external scheme://host origin, honoring proxy TLS headers."""
    configured = str(current_app.config.get("PUBLIC_URL") or "").strip().rstrip("/")
    if configured:
        return configured
    scheme = "https" if (request.is_secure or _forwarded_https()) else request.scheme
    return f"{scheme}://{request.host}"


def public_url(path: str) -> str:
    """Resolve an application-relative path to an absolute public URL."""
    if not path.startswith("/"):
        path = "/" + path
    return f"{public_origin()}{path}"


def build_link_meta(
    *,
    title: str | None = None,
    description: str | None = None,
    image_filename: str = DEFAULT_IMAGE_FILENAME,
    image_alt: str = DEFAULT_IMAGE_ALT,
    canonical_path: str | None = None,
) -> LinkPreviewMeta:
    """Build absolute Open Graph / Twitter Card metadata for the current request."""
    path = canonical_path if canonical_path is not None else (request.path or "/")
    image_path = url_for("static", filename=image_filename)
    return LinkPreviewMeta(
        site_name=DEFAULT_SITE_NAME,
        title=(title or DEFAULT_TITLE).strip(),
        description=(description or DEFAULT_DESCRIPTION).strip(),
        url=public_url(path),
        image_url=public_url(image_path),
        image_type="image/png",
        image_width=DEFAULT_IMAGE_WIDTH,
        image_height=DEFAULT_IMAGE_HEIGHT,
        image_alt=image_alt.strip(),
    )


def register_link_metadata(application: Flask) -> None:
    """Register the link-preview template helper and /favicon.ico endpoint."""

    @application.route("/favicon.ico", methods=["GET", "HEAD"])
    def favicon():
        return current_app.send_static_file("favicon.ico")

    application.add_template_global(build_link_meta, "link_meta")
