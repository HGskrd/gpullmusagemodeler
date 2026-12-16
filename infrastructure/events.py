"""Infrastructure events."""

from __future__ import annotations

from typing import Optional

from data import GPUS


def _api_gpu_count(value: object) -> int | None:
    """Keep positive whole counts; rejected input and legacy markup are unknown."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0 and value.is_integer():
        return int(value)
    return None


# ---------------------------------------------------------------------------
# Admin payload: visitors -> sessions -> normalized events
# ---------------------------------------------------------------------------


def _plan_maps(plan: Optional[dict]):
    if not plan:
        return {}, {}
    gpus = {
        row[0]: {"key": row[1], "qty": row[2], "cost": row[3] if len(row) > 3 else 0}
        for row in plan.get("g", [])
    }
    models = {
        row[0]: {
            "key": row[1],
            "prec": row[2],
            "gpu_uid": row[3],
            "count": row[4],
            "fits": row[5],
            "need_gb": row[6],
        }
        for row in plan.get("m", [])
    }
    return gpus, models


def _int(value, default=None):
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


def _fit_result(plan: Optional[dict]) -> Optional[dict]:
    gpus, models = _plan_maps(plan)
    if not models:
        return None
    failing = [m for m in models.values() if m["fits"] is False]
    if failing:
        first = failing[0]
        pool = gpus.get(first["gpu_uid"])
        vram = 0.0
        if pool and pool["key"] in GPUS:
            vram = GPUS[pool["key"]].mem / 1e9 * max(0, first["count"] or 0)
        return {
            "fits": False,
            "model": first["key"],
            "prec": first["prec"],
            "gpu": pool["key"] if pool else None,
            "qty": first["count"],
            "need_gb": first["need_gb"],
            "vram_gb": round(vram),
        }
    if any(m["fits"] is not True for m in models.values()):
        return {"fits": None, "need_gb": None, "vram_gb": None}
    need = sum(m["need_gb"] or 0 for m in models.values())
    vram = sum(GPUS[p["key"]].mem / 1e9 * p["qty"] for p in gpus.values() if p["key"] in GPUS)
    return {"fits": True, "need_gb": round(need), "vram_gb": round(vram)}


_FIT_SENSITIVE = {
    "gpu_add",
    "gpu_qty",
    "gpu_remove",
    "model_add",
    "model_add_many",
    "model_auto",
    "model_remove",
    "model_prec",
    "model_count",
    "model_gpu_pool",
    "model_strat",
    "model_spec",
    "settings_mu",
    "settings_non_kv",
    "scenario_import",
}
_ALWAYS_REPORT_FIT = {"model_add", "model_add_many", "model_auto", "model_prec", "model_count"}

# Events that carry a plan snapshot without the visitor having changed it.
_VIEW_ONLY = {
    "open",
    "econ_view",
    "use_cases_view",
    "explainer_view",
    "export_report",
    "scenario_export",
    "use_case_export",
}

_PASSTHROUGH = {
    "session_reset",
    "compare_duplicate",
    "compare_close",
    "scenario_import",
    "export_report",
    "scenario_export",
    "use_case_export",
    "use_cases_view",
    "explainer_view",
}


def _normalize(raw_type: str, detail: dict, prev: dict) -> list[dict]:
    """Translate one stored event into display events, using the previous plan per panel."""
    panel = detail.get("p", "A")
    form = detail.get("f", {})
    extra = detail.get("x", {})
    plan = detail.get("plan")
    prev_plan = prev.get(panel)
    prev_gpus, prev_models = _plan_maps(prev_plan)
    gpus, models = _plan_maps(plan)
    out: list[dict] = []

    def model_from_uid(uid):
        uid = _int(uid)
        return models.get(uid) or prev_models.get(uid)

    if raw_type == "open":
        out.append({"type": "open", "path": extra.get("path", "/")})
    elif raw_type == "gpu_add":
        key = form.get("gpu_type")
        qty = next((p["qty"] for p in gpus.values() if p["key"] == key), _int(form.get("count"), 8))
        out.append(
            {
                "type": "compare_gpu" if panel == "B" else "gpu_add",
                "gpu": key,
                "qty": qty,
                "side": panel,
            }
        )
    elif raw_type in ("gpu_qty", "gpu_remove", "gpu_cost"):
        uid = _int(form.get("uid"))
        pool = gpus.get(uid) or prev_gpus.get(uid)
        if pool:
            if raw_type == "gpu_qty":
                out.append(
                    {
                        "type": "compare_gpu" if panel == "B" else "gpu_qty",
                        "gpu": pool["key"],
                        "qty": pool["qty"],
                        "side": panel,
                    }
                )
            elif raw_type == "gpu_remove":
                out.append({"type": "gpu_remove", "gpu": pool["key"]})
            else:
                out.append({"type": "gpu_cost", "gpu": pool["key"], "usd_hr": pool["cost"]})
    elif raw_type in ("model_add", "model_add_many", "model_auto"):
        added = (
            [m for uid, m in models.items() if uid not in prev_models]
            if prev_plan
            else list(models.values())
        )
        if raw_type == "model_add" and form.get("model_key"):
            added = [m for m in added if m["key"] == form["model_key"]] or added
        for m in added:
            out.append(
                {
                    "type": "model_add",
                    "model": m["key"],
                    "prec": m["prec"],
                    "auto": raw_type == "model_auto",
                    "side": panel,
                }
            )
    elif raw_type == "model_add_rejected":
        error = extra.get("error", "")
        if "does not fit" in error:
            reason = "fits_nowhere"
        elif "Add a GPU pool" in error:
            reason = "no_gpu"
        else:
            reason = "invalid"
        out.append(
            {
                "type": "model_rejected",
                "model": extra.get("model") or form.get("model_key"),
                "error": error,
                "reason": reason,
            }
        )
    elif raw_type == "model_remove":
        m = prev_models.get(_int(form.get("uid")))
        if m:
            out.append({"type": "model_remove", "model": m["key"]})
    elif raw_type == "model_prec":
        m = model_from_uid(form.get("uid"))
        if m:
            out.append({"type": "model_prec", "model": m["key"], "prec": m["prec"]})
    elif raw_type == "model_count":
        m = model_from_uid(form.get("uid"))
        if m:
            out.append({"type": "model_count", "model": m["key"], "count": m["count"]})
    elif raw_type in (
        "model_gpu_pool",
        "model_strat",
        "model_spec",
        "model_auto_exclude",
        "model_auto_reallow",
    ):
        m = model_from_uid(form.get("uid"))
        what = {
            "model_gpu_pool": "moved to another GPU pool",
            "model_strat": f"TP/PP/DP {form.get('tp', '?')}/{form.get('pp', '1')}/{form.get('dp', '?')}",
            "model_spec": f"speculative decoding: {form.get('method', 'off')}",
            "model_auto_exclude": "excluded from auto-pick",
            "model_auto_reallow": "re-allowed in auto-pick",
        }[raw_type]
        out.append(
            {"type": "model_tune", "model": (m or {}).get("key") or form.get("key"), "what": what}
        )
    elif raw_type == "mode":
        out.append({"type": "mode", "mode": form.get("mode") or (plan or {}).get("mode")})
    elif raw_type in ("dist_preset", "dist_slide", "task_preset", "task_length"):
        out.append(
            {
                "type": "workload",
                "what": raw_type.replace("_", " "),
                "detail": form.get("preset") or form.get("key") or form.get("kind") or "",
            }
        )
    elif raw_type.startswith("settings_"):
        out.append(
            {
                "type": "settings",
                "what": raw_type[len("settings_") :],
                "key": form.get("key", ""),
                "value": form.get("value", ""),
            }
        )
    elif raw_type.startswith("projection_"):
        out.append(
            {
                "type": "projection",
                "what": raw_type[len("projection_") :],
                "key": form.get("key", ""),
            }
        )
    elif raw_type in ("project_add", "project_add_all"):
        out.append(
            {
                "type": "use_case_add",
                "use_case": form.get("preset")
                or ("all presets" if raw_type == "project_add_all" else "custom"),
            }
        )
    elif raw_type.startswith("project_") or raw_type.startswith("use_case_def"):
        out.append({"type": "use_case_edit", "what": raw_type, "field": form.get("field", "")})
    elif raw_type == "econ_view":
        out.append({"type": "econ_view", "page": extra.get("page", "")})
    elif raw_type == "api_call":
        call = {
            "type": "api_call",
            "endpoint": extra.get("endpoint", ""),
            "status": extra.get("status", 200),
        }
        if extra.get("gpus"):
            call["gpu"], call["qty"] = extra["gpus"][0][0], extra["gpus"][0][1]
            # Previously stored events may predate the capture boundary.
            call["qty"] = _api_gpu_count(call["qty"])
        if extra.get("models"):
            call["model"], call["prec"] = extra["models"][0][0], extra["models"][0][1]
        if "fits" in extra:
            call["fits"] = extra["fits"]
        if extra.get("unknown"):
            call["unknown"] = extra["unknown"]
        if extra.get("error"):
            call["error"] = extra["error"]
        out.append(call)
    elif raw_type in _PASSTHROUGH:
        out.append({"type": raw_type})
    else:
        out.append({"type": "other", "what": raw_type})

    if plan is not None:
        prev[panel] = plan
    return out


def _final(plan: Optional[dict]) -> Optional[dict]:
    if plan is None:
        return None
    gpus, models = _plan_maps(plan)
    fit = None
    if models:
        values = [m["fits"] for m in models.values()]
        fit = False if False in values else (True if all(v is True for v in values) else None)
    return {
        "gpus": [{"key": p["key"], "qty": p["qty"]} for p in gpus.values()],
        "models": [
            {
                "key": m["key"],
                "prec": m["prec"],
                "fits": m["fits"],
                "gpu": gpus[m["gpu_uid"]]["key"] if m["gpu_uid"] in gpus else None,
                "qty": m["count"],
            }
            for m in models.values()
        ],
        "fit": fit,
    }
