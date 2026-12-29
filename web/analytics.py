"""Web analytics."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import urlsplit

from flask import current_app, g, request, session

from data import GPUS, MODELS
from domain.configuration import PlannerState
from engine.placement.resolution import evaluate_deployment
from infrastructure.audience import catalog_payload, channel_for, classify_user_agent
from infrastructure.audience import gpu_class as gpu_class
from infrastructure.audience import model_kind as model_kind
from infrastructure.events import (
    _ALWAYS_REPORT_FIT,
    _FIT_SENSITIVE,
    _VIEW_ONLY,
    _api_gpu_count,
    _final,
    _fit_result,
    _normalize,
)
from web.config import ADMIN_SESSION_KEY
from web.middleware import _tab_id, _visitor_id

SESSION_GAP_MS = 30 * 60 * 1000
_TOUCH_INTERVAL_MS = 10 * 60 * 1000
_CACHE_LIMIT = 50_000


# ---------------------------------------------------------------------------
# Request context and visitor identity
# ---------------------------------------------------------------------------

_known_lock = threading.Lock()
_touched: OrderedDict[str, int] = OrderedDict()
_internal: set[str] = set()


def _now_ms() -> int:
    return int(time.time() * 1000)


def _header(name: str, limit: int = 64) -> Optional[str]:
    value = (request.headers.get(name) or "").strip()
    return value[:limit] or None


def _ua_info() -> dict:
    cached = getattr(g, "analytics_ua", None)
    if cached is None:
        cached = classify_user_agent(request.headers.get("User-Agent", ""))
        g.analytics_ua = cached
    return cached


def _agent_visitor_id() -> str:
    """Pseudonymous id for cookie-less agents: salted, rotating daily, no IP kept."""
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    raw = "|".join(
        (
            str(current_app.secret_key),
            day,
            request.remote_addr or "",
            request.headers.get("User-Agent", ""),
        )
    )
    return "agent-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def analytics_visitor_id() -> str:
    if _ua_info()["device"] == "agent" and not request.cookies.get("planner_vid"):
        return _agent_visitor_id()
    return _visitor_id()


def request_context() -> dict:
    ua = _ua_info()
    country = _header("CF-IPCountry", 2)
    if country and (not country.isalpha() or country.upper() in {"XX", "T1"}):
        country = None
    landing = request.method == "GET"
    ref_host = None
    referrer = request.headers.get("Referer", "") if landing else ""
    if referrer:
        try:
            host = (urlsplit(referrer).hostname or "").lower()
        except ValueError:
            host = ""
        if host and host != (request.host or "").split(":")[0].lower():
            ref_host = host[:120]
    lang = (request.headers.get("Accept-Language") or "").split(",")[0].split(";")[0].strip()
    return {
        "country": country.upper() if country else None,
        "region": _header("CF-Region"),
        "city": _header("CF-IPCity"),
        "timezone": _header("CF-Timezone"),
        "lang": lang[:24] or None,
        "device": ua["device"],
        "os": ua["os"],
        "agent": ua["agent"],
        "referrer_host": ref_host,
        "utm_source": (request.args.get("utm_source") or "")[:64] or None,
        "utm_medium": (request.args.get("utm_medium") or "")[:64] or None,
        "utm_campaign": (request.args.get("utm_campaign") or "")[:64] or None,
        "entry_path": request.path[:120] if landing else None,
    }


def _enabled() -> bool:
    return bool(current_app.config.get("TRACKING_ENABLED")) and not _ua_info()["crawler"]


def _store():
    return current_app.extensions["snapshot_store"]


def _safely(action, *args, **kwargs) -> bool:
    try:
        action(*args, **kwargs)
        return True
    except Exception:  # analytics must never fail a request
        current_app.logger.warning("Visitor analytics write failed", exc_info=True)
        return False


def touch_visitor(visitor_id: Optional[str] = None, overrides: Optional[dict] = None) -> None:
    """Record first-touch context once, then refresh last_seen at most every 10 min."""
    if not current_app.config.get("TRACKING_ENABLED") or (
        overrides is None and _ua_info()["crawler"]
    ):
        return
    visitor_id = visitor_id or analytics_visitor_id()
    now = _now_ms()
    with _known_lock:
        last = _touched.get(visitor_id)
        if last is not None and now - last < _TOUCH_INTERVAL_MS:
            return
        if not _safely(
            _store().touch_visitor, visitor_id, request_context() | (overrides or {}), now_ms=now
        ):
            return
        _touched[visitor_id] = now
        _touched.move_to_end(visitor_id)
        while len(_touched) > _CACHE_LIMIT:
            _touched.popitem(last=False)


def mark_internal_if_admin() -> None:
    if not current_app.config.get("TRACKING_ENABLED") or not session.get(ADMIN_SESSION_KEY):
        return
    visitor_id = _visitor_id()
    with _known_lock:
        if visitor_id in _internal:
            return
        if _safely(_store().mark_internal, visitor_id):
            _internal.add(visitor_id)


# ---------------------------------------------------------------------------
# Event recording
# ---------------------------------------------------------------------------

_FORM_FIELDS = (
    "gpu_type",
    "count",
    "delta",
    "uid",
    "gpu_uid",
    "model_key",
    "prec",
    "strategy",
    "method",
    "spec_k",
    "tp",
    "pp",
    "dp",
    "phase",
    "kind",
    "preset",
    "index",
    "key",
    "field",
    "cap",
    "mode",
    "value",
)


def _form_subset() -> dict:
    out: dict[str, Any] = {}
    for name in _FORM_FIELDS:
        if name in request.form:
            out[name] = str(request.form.get(name, ""))[:64]
    keys = [key for key in request.form.getlist("model_key") if key]
    if len(keys) > 1:
        out["model_keys"] = [key[:64] for key in keys[:24]]
    elif request.form.get("model_keys"):
        out["model_keys"] = [
            key.strip()[:64] for key in request.form["model_keys"].split(",")[:24] if key.strip()
        ]
    return out


def plan_summary(state: Optional[PlannerState]) -> Optional[dict]:
    """Compact GPU pools + model assignments, with whether each model fits."""
    if state is None:
        return None
    models = []
    for am in state.models:
        fits = None
        need_gb = None
        try:
            model = am.model
            need_gb = round(model.gpu_weight_bytes(am.prec) / 1e9, 1)
            pool = state.find_gpu(am.gpu_uid)
            if pool is None or am.gpu_count <= 0:
                fits = False
            else:
                fits = evaluate_deployment(state, am, pool.gpu).physical_issue is None
        except Exception:  # noqa: BLE001 - a summary must not fail the request
            fits = None
        models.append([am.uid, am.model_key, am.prec, am.gpu_uid, am.gpu_count, fits, need_gb])
    return {
        "g": [
            [gp.uid, gp.gpu_type, gp.count, round(float(gp.cost_per_gpu_hour or 0.0), 2)]
            for gp in state.gpus
        ],
        "m": models,
        "mode": state.mode,
    }


# Reasons whose repeats within a short window collapse into one event.
_COALESCE_BY = {
    "gpu_qty": ("uid",),
    "gpu_cost": ("uid",),
    "model_count": ("uid",),
    "model_strat": ("uid",),
    "dist_slide": ("kind", "index"),
    "settings_mu": (),
    "settings_non_kv": (),
    "settings_eff": ("key",),
    "settings_int": ("key",),
    "projection_pct": ("key",),
    "project_set": ("uid", "field"),
    "task_length": ("kind",),
    "use_case_def_set": ("key", "field"),
}


def record_event(
    reason: str,
    state_a: Optional[PlannerState] = None,
    state_b: Optional[PlannerState] = None,
    *,
    extra: Optional[dict] = None,
    visitor_id: Optional[str] = None,
    tab_id: Optional[str] = None,
) -> None:
    if not _enabled():
        return
    try:
        panel = "B" if request.values.get("panel") == "B" else "A"
        form = _form_subset() if request.method == "POST" else {}
        detail: dict[str, Any] = {"p": panel}
        if form:
            detail["f"] = form
        mutated = state_b if panel == "B" else state_a
        plan = plan_summary(mutated)
        if plan is not None:
            detail["plan"] = plan
        if state_b is not None:
            detail["cmp"] = True
        if extra:
            detail["x"] = extra
        coalesce = None
        if reason in _COALESCE_BY:
            parts = [reason, panel, *(form.get(name, "") for name in _COALESCE_BY[reason])]
            coalesce = ":".join(parts)
        vid = visitor_id or analytics_visitor_id()
        touch_visitor(vid)
        _store().record_event(
            visitor_id=vid,
            tab_id=tab_id or _tab_id() or "default",
            event_type=reason,
            detail=detail,
            coalesce_key=coalesce,
        )
    except Exception:  # analytics must never fail a request
        current_app.logger.warning("Visitor analytics event failed", exc_info=True)


def record_api_call(response) -> None:
    """Log one agent-API request: endpoint, status, and the scenario it asked about.

    The API is stateless and cookie-free, so callers are always grouped under the
    pseudonymous agent id, even from a browser that has a planner cookie.
    """
    if not current_app.config.get("TRACKING_ENABLED"):
        return
    try:
        extra: dict[str, Any] = {
            "endpoint": f"{request.method} {request.path}"[:80],
            "status": response.status_code,
        }
        payload = request.get_json(silent=True) if request.is_json else None
        scenario = payload.get("scenario") if isinstance(payload, dict) else None
        panel = scenario.get("panel_a") if isinstance(scenario, dict) else None
        if isinstance(panel, dict):
            # Validation may have rejected this request. Analytics has its own
            # boundary, so never treat raw request values as typed event fields.
            gpu_rows = panel.get("gpus")
            model_rows = panel.get("models")
            gpus = [
                [str(row.get("gpu_type", ""))[:64], _api_gpu_count(row.get("count"))]
                for row in (gpu_rows[:8] if isinstance(gpu_rows, list) else [])
                if isinstance(row, dict)
            ]
            models = [
                [str(row.get("model_key", ""))[:64], str(row.get("prec", ""))[:16]]
                for row in (model_rows[:8] if isinstance(model_rows, list) else [])
                if isinstance(row, dict)
            ]
            extra["gpus"] = gpus
            extra["models"] = models
            unknown = [key for key, _ in gpus if key and key not in GPUS]
            unknown += [key for key, _ in models if key and key not in MODELS]
            if unknown:
                extra["unknown"] = unknown[:8]
        result = getattr(g, "analytics_api_result", None)
        if result is not None:
            extra["fits"] = result
        if response.status_code >= 400:
            body = response.get_json(silent=True) if response.is_json else None
            if isinstance(body, dict) and body.get("error"):
                extra["error"] = str(body["error"])[:200]
        vid = _agent_visitor_id()
        touch_visitor(
            vid, {"device": "agent", "os": None, "agent": _ua_info()["agent"] or "API client"}
        )
        _store().record_event(
            visitor_id=vid,
            tab_id="api",
            event_type="api_call",
            detail={"x": extra},
        )
    except Exception:  # analytics must never fail a request
        current_app.logger.warning("Visitor analytics API log failed", exc_info=True)


def build_admin_payload(store, *, days: int) -> dict:
    now = _now_ms()
    since = now - days * 86_400_000
    raw = store.list_analytics(since_ms=since)
    by_visitor: dict[str, list[dict]] = {}
    for event in raw["events"]:
        by_visitor.setdefault(event["visitor_id"], []).append(event)

    visitors = []
    for row in raw["visitors"]:
        vid = row["visitor_id"]
        events = by_visitor.pop(vid, [])
        visitors.append(_visitor_payload(row, events))
    # Events whose visitor row was pruned or never written still count.
    for vid, events in by_visitor.items():
        visitors.append(
            _visitor_payload(
                {"visitor_id": vid, "first_seen": events[0]["t"], "last_seen": events[-1]["t"]},
                events,
            )
        )

    return {
        "meta": {
            "now": now,
            "start": since,
            "days": days,
            "truncated": raw["truncated"],
            "status": store.analytics_status(),
        },
        "catalog": catalog_payload(),
        "visitors": visitors,
    }


def _visitor_payload(row: dict, events: list[dict]) -> dict:
    sessions: list[dict] = []
    current = None
    prev: dict[str, dict] = {}
    last_fit: Optional[bool] = None
    for event in events:
        if current is None or event["t"] - current["end"] > SESSION_GAP_MS:
            current = {
                "id": f"{row['visitor_id'][:6]}-{len(sessions) + 1}",
                "start": event["t"],
                "end": event["t"],
                "tabs": [],
                "events": [],
                "_plan": None,
            }
            sessions.append(current)
            prev = {}
            last_fit = None
        current["end"] = event["t"]
        if event["tab_id"] not in current["tabs"]:
            current["tabs"].append(event["tab_id"])
        detail = event["detail"]
        for item in _normalize(event["type"], detail, prev):
            item["t"] = event["t"]
            current["events"].append(item)
        plan = detail.get("plan")
        # The page-load ("open") plan is the default or a restored scenario, not
        # a choice made in this visit; a visit's final plan starts at its first edit.
        if plan is not None and detail.get("p", "A") == "A" and event["type"] not in _VIEW_ONLY:
            current["_plan"] = plan
            if event["type"] in _FIT_SENSITIVE:
                result = _fit_result(plan)
                if result is not None and (
                    event["type"] in _ALWAYS_REPORT_FIT or result["fits"] != last_fit
                ):
                    current["events"].append({"type": "result", "t": event["t"], **result})
                last_fit = result["fits"] if result else None
    for s in sessions:
        s["final"] = _final(s.pop("_plan"))
        s["entry"] = next((e.get("path") for e in s["events"] if e["type"] == "open"), None)
    first = row.get("first_seen") or (events[0]["t"] if events else _now_ms())
    last = max(row.get("last_seen") or first, sessions[-1]["end"] if sessions else first)
    if not sessions:
        sessions = [
            {
                "id": f"{row['visitor_id'][:6]}-1",
                "start": first,
                "end": last,
                "tabs": [],
                "entry": row.get("entry_path"),
                "events": [{"type": "open", "path": row.get("entry_path") or "/", "t": first}],
                "final": None,
            }
        ]
    utm = "&".join(
        f"utm_{k}={row[f'utm_{k}']}"
        for k in ("source", "medium", "campaign")
        if row.get(f"utm_{k}")
    )
    return {
        "id": row["visitor_id"],
        "first": first,
        "last": last,
        "country": row.get("country"),
        "region": row.get("region"),
        "city": row.get("city"),
        "tz": row.get("timezone"),
        "lang": row.get("lang"),
        "device": row.get("device") or "unknown",
        "os": row.get("os"),
        "ua": row.get("agent"),
        "channel": channel_for(row),
        "ref": row.get("referrer_host"),
        "utm": utm or None,
        "entry": row.get("entry_path") or "/",
        "internal": bool(row.get("internal")),
        "sessions": sessions,
    }


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------

# Full-page GETs: their first hit carries the referrer, UTM tags and country.
_PAGE_EVENTS = {
    "planner.index": None,
    "planner.explainer": "explainer_view",
    "use_cases.use_cases": "use_cases_view",
    "econ.index": "econ_view",
    "econ.variant": "econ_view",
}


def _after_request(response):
    try:
        mark_internal_if_admin()
        endpoint = request.endpoint or ""
        if request.blueprint == "agent_api":
            if request.method != "HEAD":
                record_api_call(response)
        elif request.method == "GET" and response.status_code == 200 and endpoint in _PAGE_EVENTS:
            touch_visitor()
            event = _PAGE_EVENTS[endpoint]
            if event:
                page = (request.view_args or {}).get("slug") or ""
                record_event(event, extra={"page": page} if page else None, tab_id="page")
    except Exception:  # analytics must never fail a request
        current_app.logger.warning("Visitor analytics hook failed", exc_info=True)
    return response


def register_analytics(application) -> None:
    application.after_request(_after_request)
