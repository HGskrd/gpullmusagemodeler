"""Economics routes: the standalone /econ/ explorations and the swaps panel."""

import copy
import hashlib
import json

from flask import Blueprint, abort, current_app, g, jsonify, render_template, request

from engine.market.pricing import current_cloud_pricing_revision
from engine.market.projection import compute_revenue_projection
from engine.planning import pricing_key, report
from engine.study_cache import StudyResources
from planner_service import create_default_scenario, deserialize_scenario
from presentation.econ import compute_swap_recs, econ_payload
from presentation.history import history
from scenarios import serialize_scenario, validate_import_payload
from web.cache import FingerprintCache, StudyResponses, scenario_fingerprint
from web.middleware import release_request_scope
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
        state = copy.deepcopy(state)
        release_request_scope()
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


def register_studies(app):
    app.extensions["study_responses"] = StudyResponses()
    app.extensions["study_resources"] = StudyResources()
    if not app.testing:
        with app.app_context():
            prepare_default_studies(app)


def prepare_default_studies(app):
    """Compute the shipped scenarios once per worker, before accepting requests."""
    defaults = {}
    for state in create_default_scenario():
        if state is None or not state.projects or not state.gpus:
            continue
        key = _default_key(state, pricing_key())
        if key is None:
            continue
        defaults[key] = report(
            state, {"search": True, "util": 1}, resources=app.extensions["study_resources"]
        )
    app.extensions["default_studies"] = defaults
    app.extensions["default_study_html"] = {
        key: _study_html(value) for key, value in defaults.items()
    }


def _default_key(state, prices):
    # Allocation uses IDs to break ties. Imported projects may have been reordered.
    for rows in (state.projects, state.gpus, state.models):
        ids = [row.uid for row in rows]
        if ids != sorted(ids):
            return None
    return scenario_fingerprint(state), prices


@econ_bp.app_template_global()
def prepared_study(state):
    defaults = current_app.extensions.get("default_study_html")
    return defaults.get(_default_key(state, pricing_key()), "") if defaults else ""


def _bind_default(template, state):
    """Rebind only identifiers. The template is immutable and contains no visitor data."""
    result = copy.deepcopy(template)
    base = result["current"]
    for row, project in zip(base["rows"], state.projects, strict=True):
        row["uid"] = project.uid
    pools = {row["uid"]: pool.uid for row, pool in zip(base["fleet"], state.gpus, strict=True)}
    models = {row["uid"]: am.uid for row, am in zip(base["allocation"], state.models, strict=True)}
    for plan in [base, *result["plans"]]:
        for pool in plan["fleet"]:
            pool["uid"] = pools.get(pool["uid"], pool["uid"])
        for am in plan["allocation"]:
            am["gpu_uid"] = pools.get(am["gpu_uid"], am["gpu_uid"])
            am["uid"] = models.get(am["uid"], am["uid"])
    return result


@econ_bp.post("/study")
def study_report():
    raw = request.get_json()
    if not isinstance(raw, dict):
        raise ValueError("Expected planning settings.")
    panel = raw.get("panel", "A")
    if panel not in ("A", "B"):
        raise ValueError("Select a panel.")
    if "archive" in raw:
        release_request_scope()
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
        # Imported files are not retained in the browser response cache.
        return _render_study(state, raw, panel, serialize_scenario(state, None))
    live = _scoped_state(panel)
    if live is None:
        raise ValueError("Panel unavailable.")
    state = copy.deepcopy(live)
    scenario = serialize_scenario(state, None)
    standard = raw == {
        "panel": panel,
        "search": True,
        "util": 1,
    }
    prices = pricing_key()
    template = None
    if standard and current_app.extensions.get("default_studies"):
        template = current_app.extensions["default_studies"].get(_default_key(state, prices))
    progressive = standard and template is None and request.headers.get("X-Study-First") == "1"
    # Include UIDs: exports, evaluation overrides and pipeline links use them.
    fingerprint = hashlib.sha256(
        json.dumps([scenario, raw, prices], sort_keys=True).encode()
    ).digest()
    cache: StudyResponses = current_app.extensions["study_responses"]
    key = (g.visitor_id, g.planner_scope_id, panel, fingerprint)
    if progressive:
        cached = cache.get(key)
        if cached is not None:
            return current_app.response_class(cached, mimetype="application/json")
    body = cache.compute(
        (*key, progressive) if progressive else key,
        lambda: _render_study(state, raw, panel, scenario, progressive, template).get_data(),
        release_request_scope,
    )
    return current_app.response_class(body, mimetype="application/json")


def _render_study(state, raw, panel, scenario, first_pair=False, template=None):
    result = (
        _bind_default(template, state)
        if template is not None
        else report(
            state, raw, resources=current_app.extensions["study_resources"], first_pair=first_pair
        )
    )
    if first_pair:
        result["best"] = None
        return jsonify(
            partial=True,
            html=render_template(
                "econ/study_result.html",
                r=result,
                c=result["current"],
                ranked=list(enumerate(result["plans"][1:], 1)),
                partial=True,
            ),
        )
    result["scenario"] = scenario
    result["history"] = history(state, None)
    result["panel"] = panel
    return jsonify(result=result, html=_study_html(result))


def _study_html(result):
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

    return render_template("econ/study_result.html", r=result, c=result["current"], ranked=ranked)
