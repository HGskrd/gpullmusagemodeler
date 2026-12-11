"""Economics routes: the standalone /econ/ explorations and the swaps panel."""

from flask import Blueprint, abort, current_app, g, jsonify, render_template, request

from engine.economics import (
    compute_revenue_projection,
    current_cloud_pricing_revision,
)
from engine.planning import report
from planner_service import deserialize_scenario
from presentation.econ import compute_swap_recs, econ_payload
from presentation.history import history
from scenarios import serialize_scenario, validate_import_payload
from web.cache import FingerprintCache, scenario_fingerprint
from web.session_store import (
    get_compare_state,
    get_state,
)

econ_bp = Blueprint("econ", __name__, url_prefix="/econ")

VARIANTS = {
    "flow": {
        "title": "Money & token flow",
        "desc": "Twin sankeys — one in dollars, one in tokens — showing where a day of demand ends up: captured on-prem, paid to cloud, or destroyed.",
    },
    "dashboard": {
        "title": "Executive dashboard",
        "desc": "KPI tiles, a value bridge from opportunity down to what was destroyed, and stacked demand outcomes.",
    },
    "brief": {
        "title": "Narrative brief",
        "desc": "The same numbers written out as an analyst memo — figures inline, diagnosis and actions first.",
    },
    "supply": {
        "title": "Fleet cockpit",
        "desc": "Deployed-model view: utilization, internal tariff sheet, capacity pressure, and the best model to swap in on existing GPUs.",
    },
}


def _scoped_state(panel: str = "A"):
    # _protect_and_lock_request_scope (app.py) populates g.planner_scope_id for
    # every scoped endpoint before this blueprint runs.
    scope_id = getattr(g, "planner_scope_id", None) or f"{g.visitor_id}:default"
    if panel == "B":
        return get_compare_state(scope_id)
    return get_state(scope_id)


def _context(variant: str | None = None) -> dict:
    state = _scoped_state()
    return {
        "variant": variant,
        "variants": VARIANTS,
        "state": state,
        "panel": "A",
        "ep": econ_payload(state),
    }


@econ_bp.get("/")
def index():
    return render_template("econ/index.html", **_context())


@econ_bp.get("/swaps")
def swaps():
    """Lazy model-swap recommendations for the dashboard/brief/fleet views.

    Kept out of the main HTMX response path: the search costs ~300ms and would
    otherwise tax every slider tick.
    """
    panel = request.args.get("panel", "A")
    state = _scoped_state("B" if panel == "B" else "A")
    if state is None:
        return ""
    cache: FingerprintCache = current_app.extensions["swap_recommendation_cache"]
    fingerprint = scenario_fingerprint(state) + repr(
        ([(am.uid, am.gpu_uid) for am in state.models], current_cloud_pricing_revision())
    )
    cached = cache.get(fingerprint)
    if cached is None:
        p = compute_revenue_projection(state)
        cached = cache.put(
            fingerprint,
            {"projection": p, "swap_recs": compute_swap_recs(state, p)},
        )
    p = cached["projection"]
    return render_template(
        "partials/econ/swaps.html",
        swap_recs=cached["swap_recs"],
        gpu_recs=p["recommendations"],
        view=request.args.get("view", "table"),
        panel=panel,
        unit=p["workload_unit"] if not p["mixed_workload_units"] else None,
        cloud_on=bool(getattr(state, "cloud_enabled", True)),
    )


@econ_bp.get("/<slug>")
def variant(slug: str):
    if slug not in VARIANTS:
        abort(404)
    return render_template(f"econ/{slug}.html", **_context(slug))


@econ_bp.post("/study")
def study_report():
    raw = request.get_json()
    if not isinstance(raw, dict):
        raise ValueError("Expected planning settings.")
    panel = raw.get("panel", "A")
    if panel not in ("A", "B"):
        raise ValueError("Select a panel.")
    state = _scoped_state(panel)
    if "archive" in raw:
        archive = raw["archive"]
        validate_import_payload(archive)
        state, _ = deserialize_scenario(archive)
        # Archived work is detached. Restore project ids referenced by the pipeline
        # and evaluations, without introducing those ids into the live session.
        original = archive["panel_a"]["projects"]
        ids = [item.get("uid") for item in original]
        if (
            len(ids) != len(state.projects)
            or any(type(i) is not int for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Invalid archived project identities.")
        for project, uid in zip(state.projects, ids):
            project.uid = uid
        panel = "Archive"
    if state is None:
        raise ValueError("Panel unavailable.")
    result = report(state, raw)
    result["scenario"] = serialize_scenario(state, None)
    result["history"] = history(state, None)
    result["panel"] = panel
    # Keep export indices stable while showing the strongest alternatives first.
    ranked = sorted(
        enumerate(result["plans"][1:], 1),
        key=lambda pair: (
            pair[1]["label"] != result["best"],
            not pair[1]["eligible"],
            not pair[1]["frontier"],
            -pair[1]["coverage"],
        ),
    )

    return jsonify(
        result=result,
        html=render_template(
            "econ/study_result.html", r=result, c=result["current"], ranked=ranked
        ),
    )
