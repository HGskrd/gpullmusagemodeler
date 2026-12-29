"""Planner configuration routes.

GPU pools, model assignments, distributions, efficiency settings, task
presets and the projection levers."""

import json

from flask import (
    Blueprint,
    jsonify,
    make_response,
    render_template,
    request,
)

from application.mutations import (
    add_all_projects,
    apply_and_retune,
    apply_task_length,
    apply_task_preset,
    change_project,
    set_setting,
)
from application.strategies import set_model_strat
from data import (
    MODELS,
    PRECISIONS,
)
from data.elo import calibration
from data.hardware_picker import purchasable_gpu_keys
from domain.bounds import (
    EFFICIENCY_SETTING_BOUNDS,
    INTEGER_SETTING_BOUNDS,
)
from domain.demand import (
    TECH_SAVVINESS_MULTIPLIERS,
    set_company_size,
    set_tech_savviness,
)
from domain.hardware import (
    add_gpu,
    auto_exclude_model,
    auto_reallow_model,
    remove_gpu,
    remove_model,
    set_gpu_cost,
    set_gpu_machines,
)
from domain.projects import (
    add_project,
    remove_project,
    set_project_day_shape,
    set_project_scale_locked,
)
from domain.settings import normalize_auto_strategy, normalize_plot_mode
from domain.workloads import set_dist_preset, set_dist_value
from engine.placement.allocations import apply_allocation, selected_models
from engine.placement.selection import auto_select_models
from planner_service import (
    add_model,
    add_models,
    apply_gpu_expansion,
    apply_model_swap,
    change_artifact,
    change_gpu_qty,
    change_spec_method,
    create_default_scenario,
    set_model_gpu_count,
    set_model_gpu_pool,
    set_model_prec,
)
from presentation.deployment_options import deployment_options
from presentation.placement_view import machine_options
from scenarios import (
    replace_project_set,
    serialize_project_set,
)
from web.analytics import record_event
from web.api import get_cached_chart_json
from web.helpers import (
    _bounded_int,
    _event_htmx_response,
    _finite_float,
    _form_float,
    _form_int,
    _htmx_response,
    _load_import_json,
    _planner_view_context,
    _record_snapshot,
    _request_state,
    _template_context,
    _tracked_htmx_response,
    mode_panel_variant,
    with_planner_state,
)
from web.middleware import (
    _scope_id,
    _tab_id,
)
from web.session_store import (
    get_compare_state,
    get_state,
)

planner_bp = Blueprint("planner", __name__)


@planner_bp.get("/frontier")
def frontier():
    return render_template(
        "frontier.html", calibration=calibration(), aa_calibration=calibration(aa=True)
    )


@planner_bp.route("/")
def index():
    tab_id = _tab_id(optional=True)
    if tab_id is None:
        default_a, default_b = create_default_scenario()
        return render_template(
            "index.html",
            A=default_a,
            B=default_b,
            needs_tab_sync=True,
            **_planner_view_context(default_a, default_b),
        )

    sa = get_state(_scope_id())
    sb = get_compare_state(_scope_id())
    _record_snapshot("open", sa, sb)
    return render_template("index.html", A=sa, B=sb, **_planner_view_context(sa, sb))


@planner_bp.route("/explainer")
def explainer():
    return render_template("explainer.html")


@planner_bp.get("/components")
def components():
    """Show every UI component, using the default scenario instead of the visitor's."""
    state_a, state_b = create_default_scenario()
    return render_template(
        "components.html", A=state_a, B=state_b, **_planner_view_context(state_a, state_b)
    )


@planner_bp.route("/gpu/add", methods=["POST"])
@with_planner_state
def gpu_add(s):
    gpu_type = request.form.get("gpu_type")
    if gpu_type not in purchasable_gpu_keys():
        return jsonify({"error": "Invalid GPU type"}), 400

    count = _form_int("count", 8)
    if count <= 0:
        return jsonify({"error": "Count must be positive"}), 400

    add_gpu(s, gpu_type, count)
    return _tracked_htmx_response("gpu_add", s)


@planner_bp.get("/gpu/machine-options")
def gpu_machine_options():
    state = _request_state()
    if state is None:
        return jsonify({"error": "No state found"}), 404
    gpu = state.find_gpu(_bounded_int(request.args.get("uid"), name="uid", lo=1, hi=2**53 - 1))
    if gpu is None:
        return jsonify({"error": "GPU pool not found"}), 404
    response = make_response(
        render_template(
            "partials/pool_machine_options.html",
            mo=machine_options(state, gpu),
            cur_g=gpu.gpu,
            gp=gpu,
            panel="B" if request.args.get("panel") == "B" else "A",
        )
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@planner_bp.route("/gpu/deployments", methods=["GET", "POST"])
@with_planner_state
def gpu_deployments(state):
    params = request.form if request.method == "POST" else request.args
    uid = _bounded_int(params.get("uid"), name="pool", lo=1, hi=2**53 - 1)
    pool = state.find_gpu(uid)
    if pool is None or pool.gpu_type != "DGX_SPARK":
        return jsonify(error="Select a DGX Spark pool."), 400
    models = selected_models(state, pool)
    target = _finite_float(params.get("target", 10), name="speed target", lo=0.1, hi=1e6)
    demand = {
        am.uid: _bounded_int(params.get(f"users_{am.uid}", 1), name="users", lo=1, hi=1_000_000)
        for am in models
    }
    artifacts = {am.uid: params.get(f"recipe_{am.uid}", am.artifact_id) for am in models}
    revision = state.revision
    comparison = deployment_options(
        state, pool, params.get("objective", "interactive"), target, demand, artifacts
    )
    if request.method == "POST":
        plan = next((p for p in comparison["plans"] if p.key == params.get("plan")), None)
        if not plan or params.get("revision") != str(revision):
            return jsonify(error="The comparison changed. Refresh the deployment options."), 409
        apply_allocation(state, plan)
        return _tracked_htmx_response("gpu_deployment", state)
    response = make_response(
        render_template(
            "partials/deployment_options.html",
            comparison=comparison,
            gp=pool,
            revision=revision,
            **_template_context(),
        )
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@planner_bp.route("/gpu/qty", methods=["POST"])
@with_planner_state
def gpu_qty(s):
    uid = _form_int("uid")
    if "count" in request.form:
        gp = s.find_gpu(uid)
        if gp is None:
            return jsonify({"error": "GPU pool not found"}), 404
        count = max(0, int(_form_float("count", 0.0)))
        change_gpu_qty(s, uid, count - gp.count)
    else:
        delta = _form_int("delta")
        change_gpu_qty(s, uid, delta)
    # GPU count edits can fire repeatedly while a user types or steps the
    # control: no full snapshot, and the analytics event coalesces repeats.
    return _event_htmx_response("gpu_qty", s)


@planner_bp.route("/gpu/remove", methods=["POST"])
@with_planner_state
def gpu_remove(s):
    uid = _form_int("uid")
    remove_gpu(s, uid)
    return _tracked_htmx_response("gpu_remove", s)


@planner_bp.route("/gpu/machines", methods=["POST"])
@with_planner_state
def gpu_machines(s):
    uid = _form_int("uid")
    gp = s.find_gpu(uid)
    if gp is None:
        return jsonify({"error": "GPU pool not found"}), 404
    per_machine = _form_int("gpus_per_machine", gp.gpus_per_machine)
    network = _finite_float(
        request.form.get("network_gbps", gp.network_gbps_per_gpu),
        name="network_gbps",
        lo=0.0,
        hi=3200.0,
    )
    apply_and_retune(
        s, set_gpu_machines, uid, per_machine, network, request.form.get("spark_fabric")
    )
    return _tracked_htmx_response("gpu_machines", s)


@planner_bp.route("/gpu/cost", methods=["POST"])
@with_planner_state
def gpu_cost(s):
    uid = _form_int("uid")
    # A cost has no thousands separator, so a comma can only be a locale decimal.
    raw_cost = (request.form.get("value") or "").replace("$", "").replace(",", ".").strip()
    cost = _finite_float(raw_cost or 0.0, name="value", lo=0.0, hi=1e6)
    set_gpu_cost(s, uid, cost)
    # Like GPU quantity, cost edits are high-frequency numeric updates.
    return _event_htmx_response("gpu_cost", s)


@planner_bp.route("/model/add", methods=["POST"])
@with_planner_state
def model_add(s):
    model_key = request.form.get("model_key")
    if model_key not in MODELS or MODELS[model_key].hidden:
        return jsonify({"error": "Invalid model key"}), 400

    try:
        add_model(s, model_key, artifact_id=request.form.get("artifact_id", ""))
    except ValueError as error:
        # "Doesn't fit anywhere" is the clearest friction signal; log it.
        record_event(
            "model_add_rejected",
            get_state(_scope_id()),
            get_compare_state(_scope_id()),
            extra={"model": model_key, "error": str(error)[:200]},
        )
        raise
    return _event_htmx_response("model_add", s)


@planner_bp.route("/model/add-many", methods=["POST"])
@with_planner_state
def model_add_many(s):
    model_keys = [key for key in request.form.getlist("model_key") if key]
    if not model_keys and request.form.get("model_keys"):
        model_keys = [
            key.strip() for key in request.form.get("model_keys", "").split(",") if key.strip()
        ]
    if not model_keys:
        return jsonify({"error": "No model keys supplied"}), 400
    invalid = [key for key in model_keys if key not in MODELS or MODELS[key].hidden]
    if invalid:
        return jsonify({"error": "Invalid model key"}), 400

    add_models(s, model_keys)
    return _event_htmx_response("model_add_many", s)


@planner_bp.route("/model/auto", methods=["POST"])
@with_planner_state
def model_auto(s):
    strategy = normalize_auto_strategy(
        request.form.get("strategy")
        or request.form.get("auto_strategy")
        or getattr(s, "auto_strategy", None)
    )
    auto_select_models(s, strategy)
    return _tracked_htmx_response("model_auto", s)


@planner_bp.route("/model/auto-exclude", methods=["POST"])
@with_planner_state
def model_auto_exclude(s):
    uid = _form_int("uid")
    auto_exclude_model(s, uid)
    return _event_htmx_response("model_auto_exclude", s)


@planner_bp.route("/model/auto-reallow", methods=["POST"])
@with_planner_state
def model_auto_reallow(s):
    model_key = request.form.get("key", "")
    auto_reallow_model(s, model_key)
    return _event_htmx_response("model_auto_reallow", s)


@planner_bp.route("/model/swap", methods=["POST"])
@with_planner_state
def model_swap(s):
    model_key = request.form.get("model_key", "")
    if model_key not in MODELS or MODELS[model_key].hidden:
        return jsonify({"error": "Invalid model key"}), 400
    precision = request.form.get("prec", "")
    if precision not in PRECISIONS:
        return jsonify({"error": "Invalid precision"}), 400
    apply_model_swap(s, _form_int("uid"), model_key, precision)
    return _tracked_htmx_response("model_swap", s)


@planner_bp.route("/model/grow", methods=["POST"])
@with_planner_state
def model_grow(s):
    added = _bounded_int(request.form.get("added", "1"), name="added", lo=1, hi=64)
    apply_gpu_expansion(s, _form_int("uid"), added)
    return _tracked_htmx_response("model_grow", s)


@planner_bp.route("/model/remove", methods=["POST"])
@with_planner_state
def model_remove(s):
    uid = _form_int("uid")
    remove_model(s, uid)
    return _event_htmx_response("model_remove", s)


@planner_bp.route("/model/prec", methods=["POST"])
@with_planner_state
def model_prec(s):
    uid = _form_int("uid")
    prec = request.form.get("prec")
    if prec not in PRECISIONS:
        return jsonify({"error": "Invalid precision"}), 400

    set_model_prec(s, uid, prec)
    return _event_htmx_response("model_prec", s)


@planner_bp.route("/model/artifact", methods=["POST"])
@with_planner_state
def model_artifact(s):
    uid = _form_int("uid")
    change_artifact(s, uid, request.form)
    return _htmx_response(s)


@planner_bp.route("/model/spec", methods=["POST"])
@with_planner_state
def model_spec(s):
    uid = _form_int("uid")
    method = request.form.get("method", "off")
    try:
        spec_k = _form_int("spec_k", 0)
    except (TypeError, ValueError):
        spec_k = 0
    fell_back = change_spec_method(s, uid, method, spec_k)
    response = _event_htmx_response("model_spec", s)
    if fell_back:
        response.headers["HX-Trigger"] = json.dumps(
            {
                "refreshChart": {},
                "plannerNotice": {
                    "message": "Speculative decoding is unavailable for this configuration. Kept target-only decoding."
                },
            }
        )
    return response


@planner_bp.route("/model/count", methods=["POST"])
@with_planner_state
def model_count(s):
    uid = _form_int("uid")
    count = _form_int("count")
    if count < 0:
        return jsonify({"error": "Count cannot be negative"}), 400

    set_model_gpu_count(s, uid, count)
    return _event_htmx_response("model_count", s)


@planner_bp.route("/model/strat", methods=["POST"])
@with_planner_state
def model_strat(s):
    uid = _form_int("uid")
    phase = request.form.get("phase", "decode")
    tp = _form_int("tp")
    pp = _form_int("pp", 1)
    dp = _form_int("dp")

    # Validate the strategy before setting
    am = s.find_model(uid)
    if am is None:
        return jsonify({"error": "Model not found"}), 404

    gp = s.find_gpu(am.gpu_uid)
    if gp is None:
        return jsonify({"error": "GPU not found"}), 404

    if not set_model_strat(s, uid, tp, pp, dp, phase):
        raise ValueError("Invalid strategy for this model/GPU combination")
    return _event_htmx_response("model_strat", s)


@planner_bp.route("/model/gpu_pool", methods=["POST"])
@with_planner_state
def model_gpu_pool(s):
    uid = _form_int("uid")
    gpu_uid = _form_int("gpu_uid")
    set_model_gpu_pool(s, uid, gpu_uid)
    return _event_htmx_response("model_gpu_pool", s)


@planner_bp.route("/dist/preset", methods=["POST"])
@with_planner_state
def dist_preset(s):
    kind = request.form.get("kind", "")
    preset = request.form.get("preset", "")
    apply_and_retune(s, set_dist_preset, kind, preset)
    return _tracked_htmx_response("dist_preset", s)


@planner_bp.route("/dist/slide", methods=["POST"])
@with_planner_state
def dist_slide(s):
    kind = request.form.get("kind")
    if kind not in {"in", "out", "embedding_doc"}:
        return jsonify({"error": "Invalid distribution kind"}), 400
    index = _bounded_int(request.form.get("index"), name="index", lo=0, hi=256)
    value = _bounded_int(request.form.get("value"), name="value", lo=0, hi=1_000_000)
    apply_and_retune(s, set_dist_value, kind, index, value)
    return _tracked_htmx_response("dist_slide", s)


@planner_bp.route("/settings/mu", methods=["POST"])
@with_planner_state
def settings_mu(s):
    value = _bounded_int(request.form.get("value"), name="gpu_mem_util", lo=50, hi=98)
    set_setting(s, "mu", value / 100)
    return _tracked_htmx_response("settings_mu", s)


@planner_bp.route("/settings/non-kv", methods=["POST"])
@with_planner_state
def settings_non_kv(s):
    value = _finite_float(
        request.form.get("value"), name="profiled non-KV memory", lo=0.0, hi=4096.0
    )
    set_setting(s, "profiled_non_kv_gb", value)
    return _tracked_htmx_response("settings_non_kv", s)


@planner_bp.route("/settings/eff", methods=["POST"])
@with_planner_state
def settings_eff(s):
    key = request.form.get("key", "")
    bounds = EFFICIENCY_SETTING_BOUNDS.get(key)
    if bounds is None:
        return jsonify({"error": "Invalid efficiency setting"}), 400
    lo, hi = bounds
    value = _finite_float(request.form.get("value"), name=key, lo=lo * 100, hi=hi * 100) / 100
    set_setting(s, key, value)
    return _tracked_htmx_response("settings_eff", s)


@planner_bp.route("/settings/int", methods=["POST"])
@with_planner_state
def settings_int(s):
    key = request.form.get("key", "")
    bounds = INTEGER_SETTING_BOUNDS.get(key)
    if bounds is None:
        return jsonify({"error": "Invalid integer setting"}), 400
    value = _bounded_int(request.form.get("value"), name=key, lo=bounds[0], hi=bounds[1])
    set_setting(s, key, value)
    return _tracked_htmx_response("settings_int", s)


@planner_bp.route("/workload/company", methods=["POST"])
@with_planner_state
def workload_company(s):
    raw = str(request.form.get("value", "")).replace(",", "").strip()
    size = _bounded_int(raw or "0", name="company size", lo=1, hi=10_000_000)
    set_company_size(s, size)
    return _event_htmx_response("workload_company", s)


@planner_bp.route("/workload/savviness", methods=["POST"])
@with_planner_state
def workload_savviness(s):
    level = request.form.get("value", "")
    if level not in TECH_SAVVINESS_MULTIPLIERS:
        return jsonify({"error": "Invalid tech-savviness level"}), 400
    set_tech_savviness(s, level)
    return _tracked_htmx_response("workload_savviness", s)


@planner_bp.route("/project/lock", methods=["POST"])
@with_planner_state
def project_lock(s):
    locked = request.form.get("value") in ("on", "true", "1")
    set_project_scale_locked(s, _form_int("uid"), locked)
    return _tracked_htmx_response("project_lock", s)


@planner_bp.route("/project/day-shape", methods=["POST"])
@with_planner_state
def project_day_shape(s):
    set_project_day_shape(s, _form_int("uid"), request.form.get("value", ""))
    return _tracked_htmx_response("project_day_shape", s)


@planner_bp.route("/project/add", methods=["POST"])
@with_planner_state
def project_add(s):
    preset_key = request.form.get("preset") or None
    apply_and_retune(s, add_project, preset_key)
    return _tracked_htmx_response("project_add", s)


@planner_bp.route("/project/add-all", methods=["POST"])
@with_planner_state
def project_add_all(s):
    add_all_projects(s)
    return _tracked_htmx_response("project_add_all", s)


@planner_bp.route("/project/remove", methods=["POST"])
@with_planner_state
def project_remove(s):
    uid = _form_int("uid", 0)
    apply_and_retune(s, remove_project, uid)
    return _tracked_htmx_response("project_remove", s)


@planner_bp.route("/project/set", methods=["POST"])
@with_planner_state
def project_set(s):
    uid = _form_int("uid", 0)
    field_name = request.form.get("field", "")
    raw_value = request.form.get("value", "")
    change_project(s, uid, field_name, raw_value, request.form.get("cap", ""))
    return _tracked_htmx_response("project_set", s)


@planner_bp.route("/project/export")
def project_export():
    s = _request_state()
    if s is None:
        return jsonify({"error": "No state found"}), 404
    record_event("use_case_export", s)
    payload = serialize_project_set(s)
    body = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    resp = make_response(body)
    resp.headers["Content-Type"] = "application/json; charset=utf-8"
    resp.headers["Content-Disposition"] = 'attachment; filename="use-cases.json"'
    return resp


@planner_bp.route("/project/import", methods=["POST"])
@with_planner_state
def project_import(s):
    raw = request.form.get("json", "")
    if not raw.strip():
        return jsonify({"error": "Choose a use-case JSON file first."}), 400
    payload = _load_import_json(raw)
    apply_and_retune(s, replace_project_set, payload)
    return _tracked_htmx_response("project_import", s)


def _render_mode_slots(sa, sb) -> dict[str, str]:
    """Render only the workload/memory fragments that depend on plot mode."""
    context = _template_context()
    slots: dict[str, str] = {}
    panels = [("A", sa)] + ([("B", sb)] if sb is not None else [])
    for panel, state in panels:
        slots[f"taskSlot-{panel}"] = (
            render_template("partials/task.html", state=state, panel=panel, **context)
            if state.mode in ("data", "embedding", "embedquality", "decision")
            else ""
        )
        slots[f"membarSlot-{panel}"] = render_template(
            "partials/membar.html", state=state, panel=panel, **context
        )
    return slots


@planner_bp.route("/mode", methods=["POST"])
def set_mode():
    mode = normalize_plot_mode(request.form.get("mode"))
    scope_id = _scope_id()
    sa = get_state(scope_id)
    sb = get_compare_state(scope_id)
    prev_variant = mode_panel_variant(sa.mode)
    sa.mode = mode
    if sb:
        sb.mode = mode
    if request.headers.get("X-Mode-Switch") == "json":
        record_event("mode", sa, sb)
        next_variant = mode_panel_variant(mode)
        need_chart = request.form.get("need_chart", "1") != "0"
        need_slots_raw = request.form.get("need_slots")
        need_slots = (
            need_slots_raw == "1" if need_slots_raw is not None else prev_variant != next_variant
        )
        payload: dict[str, object] = {
            "mode": mode,
            "panel_variant": next_variant,
        }
        if need_chart:
            payload["chart"] = json.loads(get_cached_chart_json(scope_id, sa, sb).body)
        if need_slots:
            payload["slots"] = _render_mode_slots(sa, sb)
        return jsonify(payload)
    return _event_htmx_response("mode", sa)


@planner_bp.route("/task/preset", methods=["POST"])
@with_planner_state
def task_preset(s):
    key = request.form.get("key", "")
    apply_task_preset(s, key)
    return _tracked_htmx_response("task_preset", s)


@planner_bp.route("/task/length", methods=["POST"])
@with_planner_state
def task_length(s):
    # The sliders send log2(tokens); cap it so a crafted value cannot ask for an
    # astronomically large integer. 2**23 stays inside the scenario import bound.
    length = 2 ** _bounded_int(request.form.get("value"), name="value", lo=0, hi=23)
    kind = request.form.get("kind")
    apply_task_length(s, kind, length)
    return _tracked_htmx_response("task_length", s)
