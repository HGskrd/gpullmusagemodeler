"""Request-scoped helpers shared by every planner blueprint.

Form coercion, planner-state lookup, the HTMX response envelope and the Jinja
context. Blueprints import from here; nothing here imports a blueprint, which
keeps ``app.py`` off the import path of the route modules.
"""

import json
import math
from functools import wraps

from flask import (
    current_app,
    make_response,
    render_template,
    request,
)

import cloud_policy
from data import (
    BATCH_SIZES,
    CAPABILITY_LABELS,
    COUNTRIES,
    DAY_SHAPES,
    DIST_PRESETS,
    EMBEDDING_DOC_BUCKETS,
    EMBEDDING_DOC_PRESETS,
    GPUS,
    INPUT_BUCKETS,
    MODEL_CAPABILITIES,
    MODELS,
    OUTPUT_BUCKETS,
    PRECISION_DESCRIPTIONS,
    PRECISION_LABELS,
    PRECISIONS,
    PROJECT_PRESETS,
    QUALITY_DOMAIN_LABELS,
    SCALE_MODELS,
    TASK_PRESETS,
    effective_quality,
    gpu_cards_by_vendor,
    gpus_by_vendor,
    models_by_category,
    quality_to_aa_intelligence,
    quality_weights_label,
    required_quality,
)
from data.deepseek_spark import SPARK_RECIPES
from data.draft_catalog import draft_exclusion
from data.hardware import SPARK_FABRICS
from domain.configuration import PlannerState
from domain.demand import (
    TECH_SAVVINESS_LABELS,
    TECH_SAVVINESS_MULTIPLIERS,
    demand_multiplier,
    effective_scale_value,
    project_demand_multiplier,
)
from domain.distributions import avg_dist, dist_percentile, normalize_dist
from domain.project import format_scale_value, scale_decimals
from domain.projects import _normalize_use_case_def, project_scale_config
from domain.settings import AUTO_MODEL_STRATEGIES, CHART_MODES, VISIBLE_PLOT_MODES
from engine.inference.overheads import effective_prefill_length
from engine.inference.parallelism import strategy_label
from engine.placement.allocations import OBJECTIVES, selected_models
from presentation.cards.drafts import draft_comparison
from presentation.cards.labels import (
    short_artifact_label,
    short_gpu_label,
    short_note,
    short_spec_label,
)
from presentation.compare import compare_summary, workload_comparison
from presentation.econ import econ_payload
from presentation.formatting import layout_label
from presentation.model_cards import get_model_info, get_model_infos, tech_scorecard
from presentation.placement_view import (
    machine_controls,
    machine_options,
    placement_view,
    pool_placement_view,
)
from scenarios import validate_import_payload
from use_case_evidence import (
    USE_CASE_DETAILS,
    USE_CASE_RESEARCH_CAPTURED_AT,
    USE_CASE_SOURCES,
)
from web.analytics import record_event
from web.config import (
    MAX_IMPORT_BYTES,
)
from web.middleware import (
    _scope_id,
    _tab_id,
    _visitor_id,
)
from web.session_store import (
    get_compare_state,
    get_state,
)


def _finite_float(raw, *, name: str, lo: float, hi: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}.")
    return value


def _bounded_int(raw, *, name: str, lo: int, hi: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer.") from None
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}.")
    return value


def _form_int(field: str, default: int | None = None) -> int:
    """Read an integer form field.

    Raises ValueError (rendered as 400) rather than letting a bare int(None)
    surface as a 500 with the interpreter's message in the response body.
    """
    raw = request.form.get(field)
    if raw is None or raw == "":
        if default is not None:
            return default
        raise ValueError(f"{field} is required.")
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be an integer.") from None


def _form_float(field: str, default: float | None = None) -> float:
    """Read a finite float form field, raising ValueError (400) when malformed."""
    raw = request.form.get(field)
    if raw is None or raw == "":
        if default is not None:
            return default
        raise ValueError(f"{field} is required.")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a number.") from None
    if not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number.")
    return value


def _load_import_json(raw: str) -> object:
    if len(raw.encode("utf-8")) > MAX_IMPORT_BYTES:
        raise ValueError(f"Imported JSON exceeds the {MAX_IMPORT_BYTES}-byte limit.")

    def reject_constant(value: str):
        raise ValueError(f"Non-finite number {value} is not valid scenario data.")

    try:
        payload = json.loads(raw, parse_constant=reject_constant)
    except RecursionError:
        raise ValueError("Imported JSON exceeds the supported nesting depth.") from None
    validate_import_payload(payload)
    return payload


def use_case_detail_for(definition: dict) -> dict:
    """Return evidence only while a definition still matches its built-in baseline."""
    key = str(definition.get("key", ""))
    baseline = next((item for item in PROJECT_PRESETS if item["key"] == key), None)
    if baseline is None or definition != _normalize_use_case_def(baseline):
        return {}
    return USE_CASE_DETAILS.get(key, {})


def _state(panel: str = "A") -> PlannerState | None:
    if panel == "B":
        return get_compare_state(_scope_id())
    return get_state(_scope_id())


def _request_state() -> PlannerState | None:
    return _state(request.values.get("panel", "A"))


def with_planner_state(view):
    """Pass the request's planner panel to the view, or re-render if it is gone.

    Replaces the preamble every mutation handler repeated verbatim::

        s = _request_state()
        if s is None:
            return _htmx_response()

    A missing panel means the scope was pruned or reset between the page load
    and this request; re-rendering the canonical pair is the existing recovery
    and is preserved exactly.
    """

    @wraps(view)
    def wrapped(*args, **kwargs):
        state = _request_state()
        if state is None:
            return _htmx_response()
        return view(state, *args, **kwargs)

    return wrapped


# Short labels for the use-case "When" column; the open dropdown shows full names.
# "nightbatch" is an arrival curve for interactive traffic at night; batch work is
# its own choice ("any free hour"), so the curve is not offered here.
DAY_SHAPE_SHORT = {
    "workday": "Office",
    "flat": "24/7",
    "consumer": "Evening",
    "globalsaas": "Global",
    "nightbatch": "Night",
}
DAY_SHAPE_CHOICES = ("workday", "flat", "consumer", "globalsaas")


def mode_panel_variant(mode: str) -> str:
    """Identify which workload/memory panel layout a chart mode requires."""
    if mode in CHART_MODES:
        return CHART_MODES[mode].panel
    if mode in ("embedding", "data"):
        return "embed" if mode == "embedding" else "data"
    return "default"


def gateway_short_label(key: str) -> str:
    """Compressed cloud-gateway name for the Assumptions line."""
    return {
        "current": "Gemini + Mistral",
        "advocated": "+ Anthropic (Vertex EU)",
        "with_cohere": "+ Cohere",
        "with_kimi": "+ Kimi K3",
        "october_2026": "Oct 2026 releases",
        "mistral_5": "Mistral 5 Preview",
    }.get(key, key)


def _template_context() -> dict:
    return {
        "GPUS": GPUS,
        "MODELS": MODELS,
        "DIST_PRESETS": DIST_PRESETS,
        "EMBEDDING_DOC_BUCKETS": EMBEDDING_DOC_BUCKETS,
        "EMBEDDING_DOC_PRESETS": EMBEDDING_DOC_PRESETS,
        "TASK_PRESETS": TASK_PRESETS,
        "DAY_SHAPES": DAY_SHAPES,
        "DAY_SHAPE_SHORT": DAY_SHAPE_SHORT,
        "DAY_SHAPE_CHOICES": DAY_SHAPE_CHOICES,
        "gateway_short_label": gateway_short_label,
        "mode_panel_variant": mode_panel_variant,
        "CLOUD_MODELS": cloud_policy.effective_catalog(),
        "CORPO_CLOUD_PRESETS": cloud_policy.corpo_presets(),
        "CLOUD_POLICY": cloud_policy.summary(),
        "PROJECT_PRESETS": PROJECT_PRESETS,
        "MODEL_CAPABILITIES": MODEL_CAPABILITIES,
        "CAPABILITY_LABELS": CAPABILITY_LABELS,
        "QUALITY_DOMAIN_LABELS": QUALITY_DOMAIN_LABELS,
        "quality_weights_label": quality_weights_label,
        "SCALE_MODELS": SCALE_MODELS,
        "COUNTRIES": COUNTRIES,
        "VISIBLE_PLOT_MODES": VISIBLE_PLOT_MODES,
        "INPUT_BUCKETS": INPUT_BUCKETS,
        "OUTPUT_BUCKETS": OUTPUT_BUCKETS,
        "BATCH_SIZES": BATCH_SIZES,
        "PRECISIONS": PRECISIONS,
        "PRECISION_LABELS": PRECISION_LABELS,
        "PRECISION_DESCRIPTIONS": PRECISION_DESCRIPTIONS,
        "AUTO_MODEL_STRATEGIES": AUTO_MODEL_STRATEGIES,
        "USE_CASE_RESEARCH_CAPTURED_AT": USE_CASE_RESEARCH_CAPTURED_AT,
        "USE_CASE_SOURCES": USE_CASE_SOURCES,
        "use_case_detail_for": use_case_detail_for,
        "models_by_category": models_by_category,
        "gpu_cards_by_vendor": gpu_cards_by_vendor,
        "gpus_by_vendor": gpus_by_vendor,
        "normalize_dist": normalize_dist,
        "avg_dist": avg_dist,
        "dist_percentile": dist_percentile,
        "get_model_info": get_model_info,
        "get_model_infos": get_model_infos,
        "effective_prefill_length": effective_prefill_length,
        "strategy_label": strategy_label,
        "layout_label": layout_label,
        "placement_view": placement_view,
        "pool_placement_view": pool_placement_view,
        "machine_options": machine_options,
        "machine_controls": machine_controls,
        "spark_models": selected_models,
        "spark_fabrics": SPARK_FABRICS,
        "spark_recipes": SPARK_RECIPES,
        "allocation_objectives": OBJECTIVES,
        "short_artifact_label": short_artifact_label,
        "short_spec_label": short_spec_label,
        "draft_comparison": draft_comparison,
        "draft_exclusion": draft_exclusion,
        "short_note": short_note,
        "tech_scorecard": tech_scorecard,
        "workload_comparison": workload_comparison,
        "demand_multiplier": demand_multiplier,
        "effective_scale_value": effective_scale_value,
        "project_demand_multiplier": project_demand_multiplier,
        "TECH_SAVVINESS_LABELS": TECH_SAVVINESS_LABELS,
        "TECH_SAVVINESS_MULTIPLIERS": TECH_SAVVINESS_MULTIPLIERS,
        "short_gpu_label": short_gpu_label,
        "required_quality": required_quality,
        "effective_quality": effective_quality,
        "quality_to_aa_intelligence": quality_to_aa_intelligence,
        "project_scale_config": project_scale_config,
        "format_scale_value": format_scale_value,
        "scale_decimals": scale_decimals,
        "math": math,
    }


def _planner_view_context(state_a: PlannerState, state_b: PlannerState | None) -> dict:
    """Build controller-owned view models before rendering planner templates."""
    econ_a = econ_payload(state_a)
    econ_b = econ_payload(state_b) if state_b is not None else None
    return _template_context() | {
        "ECON_A": econ_a,
        "ECON_B": econ_b,
        "COMPARE": (
            compare_summary(state_a, state_b, econ_a, econ_b)
            if state_b is not None and econ_b is not None
            else None
        ),
    }


def _record_snapshot(
    reason: str, state_a: PlannerState, state_b: PlannerState | None, path: str | None = None
):
    if not current_app.config["TRACKING_ENABLED"]:
        return
    try:
        current_app.extensions["snapshot_store"].record_snapshot(
            visitor_id=_visitor_id(),
            tab_id=_tab_id() or "default",
            reason=reason,
            path=path or request.path,
            state_a=state_a,
            state_b=state_b,
        )
    except Exception:  # snapshots are best-effort; a completed mutation stays successful
        current_app.logger.warning("Planner snapshot write failed", exc_info=True)
    record_event(
        reason, state_a, state_b, extra={"path": path or request.path} if reason == "open" else None
    )


def _render_panels(sa: PlannerState, sb: PlannerState | None):
    resp = make_response(
        render_template("partials/htmx_response.html", A=sa, B=sb, **_planner_view_context(sa, sb))
    )
    resp.headers["HX-Trigger"] = "refreshChart"
    return resp


# The three responses below always render the canonical A/B pair for the
# request's scope. ``state_a`` is accepted so callers can pass the panel they
# mutated (panel B for compare-side edits); it is not used.


def _htmx_response(state_a: PlannerState | None = None):
    return _render_panels(get_state(_scope_id()), get_compare_state(_scope_id()))


def _event_htmx_response(reason: str, state_a: PlannerState | None = None):
    """Render like _htmx_response and log a slim analytics event, no full snapshot.

    For high-frequency edits (counts, precision, costs) where a full A/B
    snapshot per keystroke would be wasteful; repeats coalesce in the store.
    """
    sa = get_state(_scope_id())
    sb = get_compare_state(_scope_id())
    record_event(reason, sa, sb)
    return _render_panels(sa, sb)


def _tracked_htmx_response(reason: str, state_a: PlannerState | None = None):
    """Render like _htmx_response and record a full A/B snapshot."""
    sa = get_state(_scope_id())
    sb = get_compare_state(_scope_id())
    _record_snapshot(reason, sa, sb)
    return _render_panels(sa, sb)
