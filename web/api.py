"""Web api."""

from math import isfinite

from flask import Blueprint, current_app, jsonify, render_template, request

from data import GPUS, MODEL_KINDS, MODELS, models_by_kind
from data.hardware import normalize_gpu_count
from data.hardware_picker import picker_vendors, purchasable_gpu_keys
from data.tinybox import (
    TINYBOX_GPU_CONFIGS,
    TINYBOX_OPTIONS,
    TINYBOX_PRESET_KEYS,
    TINYBOX_REVIEWED_AT,
    tinybox_picker_configs,
)
from domain.assignments import GpuPool
from domain.configuration import PlannerState
from domain.projects import get_use_case_defs
from domain.settings import CHART_MODES
from presentation.chart_payload import _build_chart_payload
from presentation.frontier import frontier_rows
from presentation.model_picker import panel_quality_floor, picker_rows, reference_setups
from presentation.picker_artifacts import artifact_choices
from presentation.reports import format_projection_report
from web.analytics import record_event
from web.cache import CachedJson, ScopedRevisionCache, scenario_fingerprint
from web.helpers import _state, _template_context
from web.middleware import _scope_id
from web.session_store import get_compare_state, get_state

api_bp = Blueprint("api", __name__)


def get_cached_chart_json(scope_id: str, sa: PlannerState, sb: PlannerState | None) -> CachedJson:
    """Cache per scenario, mode and browser-local speed target."""
    fingerprint = scenario_fingerprint(sa) + ":" + (scenario_fingerprint(sb) if sb else "")
    target = None
    if sa.mode in ("userpareto", "usercapacity"):
        value = request.args.get("user_target", type=float)
        if value is not None and isfinite(value) and value >= 1:
            target = value
            fingerprint += f":user_target={target}"
    if sa.mode in CHART_MODES and CHART_MODES[sa.mode].uses_assignment_ids:
        # Series IDs and duplicate labels can include assignment IDs.
        fingerprint += repr([[am.uid for am in state.models] for state in (sa, sb) if state])
    cache_key = (
        fingerprint,
        "AB",
        sa.mode,
    )
    cache: ScopedRevisionCache = current_app.extensions["chart_json_cache"]
    cached = cache.get(scope_id, cache_key)
    if cached is None:
        payload = (
            _build_chart_payload(sa, sb, user_target=target)
            if target is not None
            else _build_chart_payload(sa, sb)
        )
        response = jsonify(payload)
        cached = cache.put(scope_id, cache_key, response.get_data())
    return cached


@api_bp.route("/api/chart-data")
def chart_data():
    scope_id = _scope_id()
    sa = get_state(scope_id)
    sb = get_compare_state(scope_id)
    cached = get_cached_chart_json(scope_id, sa, sb)
    response = current_app.response_class(cached.body, mimetype="application/json")
    # A weak validator is correct for both identity and middleware-gzipped
    # representations of the same JSON payload.
    response.set_etag(cached.etag, weak=True)
    response.make_conditional(request)
    return response


@api_bp.route("/api/projection-report")
def projection_report():
    sa = get_state(_scope_id())
    sb = get_compare_state(_scope_id())
    record_event("export_report", sa, sb)
    return jsonify({"text": format_projection_report(sa, sb)})


@api_bp.get("/api/frontier")
def frontier_data():
    key = request.args.get("gpu", "")
    count = request.args.get("count", type=int)
    floor = request.args.get("floor", type=float)
    if key not in purchasable_gpu_keys() or count is None or count < 1:
        return jsonify(error="Select available hardware and a positive quantity."), 400
    if floor is None or not isfinite(floor) or floor <= 0:
        return jsonify(error="Enter a positive speed in tokens per second."), 400
    try:
        count = normalize_gpu_count(key, count)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    pool = GpuPool(1, key, count)
    return jsonify(hardware=f"{count} × {pool.gpu.name}", rows=frontier_rows(pool, floor))


@api_bp.route("/picker/gpu")
def picker_gpu():
    return render_template(
        "partials/gpu_picker.html",
        panel=request.args.get("panel", "A"),
        picker_vendors=picker_vendors(),
        GPUS=GPUS,
        tinybox_options=TINYBOX_OPTIONS,
        tinybox_presets=[TINYBOX_GPU_CONFIGS[key] for key in TINYBOX_PRESET_KEYS],
        tinybox_configs=tinybox_picker_configs(),
        tinybox_reviewed_at=TINYBOX_REVIEWED_AT,
    )


@api_bp.route("/picker/model")
def picker_model():
    kind_groups = models_by_kind()
    valid_kind_keys = {kind_key for kind_key, _ in MODEL_KINDS}
    active_kind = request.args.get("kind")
    if active_kind not in valid_kind_keys or not kind_groups.get(active_kind):
        active_kind = next(
            (kind_key for kind_key, _ in MODEL_KINDS if kind_groups.get(kind_key)), None
        )
    panel = request.args.get("panel", "A")
    state = _state(panel) or get_state(_scope_id())
    # Fit/quality rows are computed only for the active tab (switching tabs
    # re-requests this route), which keeps the open well under 150 ms.
    rows = picker_rows(state, kind_groups.get(active_kind, {}), active_kind) if active_kind else {}
    return render_template(
        "partials/model_picker.html",
        panel=panel,
        models_by_kind=kind_groups,
        MODEL_KINDS=MODEL_KINDS,
        active_kind=active_kind,
        picker_rows=rows,
        has_gpus=bool(state.gpus),
        # With every GPU already assigned, "fits free GPUs" would dim every row
        # on open; start with the filter off in that case.
        has_free_gpus=any(state.free_gpu_for_pool(pool.uid) > 0 for pool in state.gpus),
        quality_floor=panel_quality_floor(state) if active_kind == "llm" else None,
    )


@api_bp.route("/picker/model/artifacts")
def picker_artifacts():
    model = MODELS.get(request.args.get("model_key", ""))
    if model is None or model.hidden:
        return jsonify({"error": "Invalid model key"}), 400
    panel = request.args.get("panel", "A")
    state = _state(panel) or get_state(_scope_id())
    return render_template(
        "partials/picker_artifacts.html",
        model=model,
        panel=panel,
        state=state,
        choices=artifact_choices(state, model),
        references=reference_setups(state, model),
    )


@api_bp.route("/picker/project")
def picker_project():
    panel = request.args.get("panel", "A")
    s = _state(panel) or get_state(_scope_id())
    context = _template_context()
    context["PROJECT_PRESETS"] = get_use_case_defs(s)
    return render_template("partials/project_picker.html", panel=panel, **context)


@api_bp.route("/healthz", methods=["GET"])
def healthz():
    storage_ok = (
        True
        if not current_app.config["TRACKING_ENABLED"]
        else current_app.extensions["snapshot_store"].healthcheck()
    )
    return jsonify({"status": "ok" if storage_ok else "degraded", "storage": storage_ok}), (
        200 if storage_ok else 503
    )
