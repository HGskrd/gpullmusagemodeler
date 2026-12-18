"""JSON export/import formats: use-case library, project set, and A/B scenario."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict
from typing import Any, Optional

from data import (
    COUNTRIES,
    DIST_PRESETS,
    EMBEDDING_DOC_BUCKETS,
    EMBEDDING_DOC_PRESETS,
    GPUS,
    INPUT_BUCKETS,
    MODELS,
    OUTPUT_BUCKETS,
    normalize_gpu_count,
    normalize_precision,
    normalize_quality_domain,
    normalize_quality_weights,
)
from data.hardware import MAX_GPU_POOLS, MAX_GPUS_PER_POOL
from data.model_archive import ARCHIVED_MODELS, MODEL_KEY_ALIASES
from domain.assignments import GpuPool, ModelAssignment, normalize_assignment_spec
from domain.configuration import PlannerState, _sync_aggregate_distribution
from domain.identity import _next_uid
from domain.project import (
    Project,
    _bounded_project_value,
    _normalize_scale_kind,
    _payload_float,
    _payload_optional_float,
    scale_value_to_tokens,
    tokens_to_scale_value,
)
from domain.projects import (
    _apply_preset_definition,
    _coerce_requires,
    _find_preset,
    _find_use_case_def,
    _normalize_use_case_def,
    _sync_projects_from_use_case_defs,
    get_use_case_defs,
    normalize_projects,
)
from domain.settings import (
    DEFAULT_SCALE_KIND,
    normalize_auto_strategy,
    normalize_corpo_cloud,
    normalize_day_shape,
    normalize_plot_mode,
)

_IMPORT_BOOLEANS = frozenset(
    {
        "cloud_enabled",
        "price_driven_demand",
        "auto_mode",
        "projection_night_batching",
        "projection_include_latent",
        "locked",
        "scale_locked",
        "batch_eligible",
    }
)
_IMPORT_STRINGS = frozenset(
    {
        "gpu_type",
        "model_key",
        "prec",
        "in_pre",
        "out_pre",
        "embedding_doc_pre",
        "mode",
        "auto_strategy",
        "workload_kind",
        "kind_key",
        "day_shape",
        "quality_domain",
        "spec_method",
    }
)


def validate_import_payload(value: Any, path: str = "import", depth: int = 0) -> None:
    """Parse type-sensitive JSON boundaries before permissive legacy normalization."""
    if depth > 64:
        raise ValueError("Imported JSON exceeds the supported nesting depth.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must be finite.")
    if isinstance(value, dict):
        for key, child in value.items():
            if key in _IMPORT_BOOLEANS and not isinstance(child, bool):
                raise ValueError(f"{path}.{key} must be a boolean.")
            if key in _IMPORT_STRINGS and child is not None and not isinstance(child, str):
                raise ValueError(f"{path}.{key} must be a string.")
            if key == "requires":
                _coerce_requires(child)
            if key == "auto_excluded" and (
                not isinstance(child, list) or not all(isinstance(k, str) for k in child)
            ):
                raise ValueError(f"{path}.{key} must be a list of model keys.")
            validate_import_payload(child, f"{path}.{key}", depth + 1)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            validate_import_payload(child, f"{path}.{index}", depth + 1)


def serialize_use_case_defs(state: PlannerState) -> dict:
    return {
        "type": "gpullm-use-case-library",
        "version": 1,
        "use_cases": copy.deepcopy(get_use_case_defs(state)),
    }


def replace_use_case_defs(state: PlannerState, payload: Any) -> int:
    validate_import_payload(payload)
    items: object
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("use_cases")
    else:
        items = None
    if not isinstance(items, list):
        raise ValueError("Use-case JSON must contain a use_cases array.")
    if len(items) > 256:
        raise ValueError("Use-case JSON may contain at most 256 definitions.")

    normalized = []
    seen = set()
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("Each use case must be a JSON object.")
        raw = (
            dict(item.get("definition", item))
            if isinstance(item.get("definition"), dict)
            else dict(item)
        )
        # Accept the earlier selected-instance export shape by folding scale into seed values.
        scale = item["scale"] if isinstance(item.get("scale"), dict) else {}
        if "tokens_day" not in raw and "tokens_day" in scale:
            raw["tokens_day"] = scale["tokens_day"]
        if "scale_value" not in raw and "value" in scale:
            raw["scale_value"] = scale["value"]
        if "latent_jobs_day" not in raw and "latent_jobs_day" in scale:
            raw["latent_jobs_day"] = scale["latent_jobs_day"]
        raw["key"] = (
            item.get("kind_key")
            or item.get("key")
            or raw.get("key")
            or item.get("name")
            or f"use_case_{idx + 1}"
        )
        raw["name"] = item.get("name") or raw.get("name") or raw["key"]
        normalized_item = _normalize_use_case_def(raw, fallback_key=f"use_case_{idx + 1}")
        base_key = normalized_item["key"]
        if base_key in seen:
            i = 2
            while f"{base_key}_{i}" in seen:
                i += 1
            normalized_item["key"] = f"{base_key}_{i}"
        seen.add(normalized_item["key"])
        normalized.append(normalized_item)

    state.use_case_defs = normalized
    _sync_projects_from_use_case_defs(state)
    return len(normalized)


def _project_definition_payload(proj: Project) -> dict:
    return {
        "difficulty": float(proj.difficulty),
        "scale_kind": copy.deepcopy(getattr(proj, "scale_kind", DEFAULT_SCALE_KIND)),
        "wtp_per_m": float(proj.wtp_per_m),
        "workload_kind": proj.workload_kind,
        "task_primitive": proj.task_primitive,
        "questions_per_request": proj.questions_per_request,
        "options_per_question": proj.options_per_question,
        "requires": sorted(proj.requires),
        "min_success_rate": float(proj.min_success_rate),
        "quality_floor": float(getattr(proj, "quality_floor", 0.0)),
        "quality_domain": normalize_quality_domain(getattr(proj, "quality_domain", "general")),
        "quality_weights": normalize_quality_weights(
            getattr(proj, "quality_weights", None),
            getattr(proj, "quality_domain", "general"),
        ),
        "batch_eligible": bool(proj.batch_eligible),
        "day_shape": proj.day_shape,
        "prefix_hit_rate": float(getattr(proj, "prefix_hit_rate", 0.0)),
        "unlock_price_per_m": float(proj.unlock_price_per_m),
        "in_pre": proj.in_pre,
        "out_pre": proj.out_pre,
    }


def _project_scale_payload(proj: Project) -> dict:
    return {
        "value": float(
            getattr(
                proj,
                "scale_value",
                tokens_to_scale_value(proj.tokens_day, getattr(proj, "scale_kind", {})),
            )
        ),
        "tokens_day": float(proj.tokens_day),
        "latent_jobs_day": float(proj.latent_jobs_day),
        "locked": bool(getattr(proj, "scale_locked", False)),
    }


def serialize_project_set(state: PlannerState) -> dict:
    """JSON-save format for the demand side only.

    Each row keeps definition and scale separate so a saved file can contain many
    use-case kinds while each organization chooses its own deployment scale.
    """
    return {
        "type": "gpullm-use-case-set",
        "version": 1,
        "use_cases": [
            {
                "name": proj.name,
                "kind_key": getattr(proj, "kind_key", "custom"),
                "scale": _project_scale_payload(proj),
                "definition": _project_definition_payload(proj),
            }
            for proj in state.projects
        ],
    }


def _payload_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _project_from_payload(state: PlannerState, item: dict) -> Project:
    kind_key = str(item.get("kind_key") or item.get("kind") or "custom")
    preset = _find_use_case_def(state, kind_key) if kind_key != "custom" else None
    if preset is None and kind_key != "custom":
        preset = _find_preset(kind_key)
    base = preset or {
        "key": "custom",
        "name": "Custom use case",
        "difficulty": 0.3,
        "tokens_day": 500e6,
        "scale_value": 500.0,
        "scale_kind": copy.deepcopy(DEFAULT_SCALE_KIND),
        "wtp_per_m": 1.0,
        "requires": (),
        "min_success_rate": 0.85,
        "quality_floor": 0.0,
        "quality_domain": "general",
        "quality_weights": {"general": 1.0},
        "batch_eligible": False,
        "prefix_hit_rate": 0.0,
        "latent_jobs_day": 0.0,
        "unlock_price_per_m": 0.0,
        "in_pre": "Chat",
        "out_pre": "Chat",
    }
    definition = _payload_dict(item.get("definition")) or item
    scale = _payload_dict(item.get("scale")) or item
    requires_raw = definition.get("requires", base.get("requires", ()))
    requires = frozenset(_coerce_requires(requires_raw))
    scale_kind_source = definition if isinstance(definition.get("scale_kind"), dict) else base
    scale_kind = _normalize_scale_kind(scale_kind_source)
    scale_value = _payload_optional_float(scale, "value")
    if scale_value is None:
        scale_value = _payload_optional_float(definition, "scale_value")
    if scale_value is None:
        scale_value = tokens_to_scale_value(
            _payload_float(scale, "tokens_day", float(base.get("tokens_day", 500e6))),
            scale_kind,
        )

    proj = Project(
        uid=_next_uid(),
        name=str(item.get("name") or base["name"])[:60],
        difficulty=_bounded_project_value(
            "difficulty",
            _payload_float(definition, "difficulty", float(base["difficulty"])),
        ),
        tokens_day=_bounded_project_value(
            "tokens_day",
            scale_value_to_tokens(scale_value, scale_kind),
        ),
        wtp_per_m=_bounded_project_value(
            "wtp_per_m",
            _payload_float(definition, "wtp_per_m", float(base["wtp_per_m"])),
        ),
        scale_value=max(0.0, float(scale_value)),
        scale_kind=copy.deepcopy(scale_kind),
        kind_key=str(base["key"]) if preset else "custom",
        scale_locked=bool(scale.get("locked", item.get("scale_locked", False))),
        batch_eligible=bool(definition.get("batch_eligible", base.get("batch_eligible", False))),
        # Legacy payloads had one portfolio day shape; projects inherit it.
        day_shape=normalize_day_shape(
            definition.get("day_shape", item.get("day_shape", state.projection_day_shape))
        ),
        workload_kind=definition.get("workload_kind", base.get("workload_kind", "llm")),
        task_primitive=definition.get("task_primitive", base.get("task_primitive", "choice")),
        questions_per_request=definition.get(
            "questions_per_request", base.get("questions_per_request", 1)
        ),
        options_per_question=definition.get(
            "options_per_question", base.get("options_per_question", 4)
        ),
        requires=requires,
        min_success_rate=_bounded_project_value(
            "min_success_rate",
            _payload_float(
                definition, "min_success_rate", float(base.get("min_success_rate", 0.85))
            ),
        ),
        quality_floor=_bounded_project_value(
            "quality_floor",
            _payload_float(definition, "quality_floor", float(base.get("quality_floor", 0.0))),
        ),
        quality_domain=normalize_quality_domain(
            definition.get("quality_domain", base.get("quality_domain", "general"))
        ),
        quality_weights=normalize_quality_weights(
            definition.get("quality_weights", base.get("quality_weights")),
            definition.get("quality_domain", base.get("quality_domain", "general")),
        ),
        prefix_hit_rate=min(
            max(
                _payload_float(
                    definition, "prefix_hit_rate", float(base.get("prefix_hit_rate", 0.0))
                ),
                0.0,
            ),
            1.0,
        ),
        latent_jobs_day=_bounded_project_value(
            "latent_jobs_day",
            _payload_float(scale, "latent_jobs_day", float(base.get("latent_jobs_day", 0.0))),
        ),
        unlock_price_per_m=_bounded_project_value(
            "unlock_price_per_m",
            _payload_float(
                definition, "unlock_price_per_m", float(base.get("unlock_price_per_m", 0.0))
            ),
        ),
        in_pre=str(definition.get("in_pre", base.get("in_pre", "Chat"))),
        out_pre=str(definition.get("out_pre", base.get("out_pre", "Chat"))),
    )
    if preset is not None:
        inherited = copy.deepcopy(proj)
        _apply_preset_definition(inherited, preset, preserve_scale=True)
        # Keep explicit imports without making the library and instance compete.
        fields = set(_project_definition_payload(proj)) - {"day_shape", "batch_eligible"}
        if (
            any(getattr(proj, key) != getattr(inherited, key) for key in fields)
            or proj.name != inherited.name
        ):
            proj.kind_key = "custom"
    return proj


def replace_project_set(state: PlannerState, payload: Any) -> int:
    validate_import_payload(payload)
    items: object
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("use_cases")
    else:
        items = None
    if not isinstance(items, list):
        raise ValueError("Use-case JSON must contain a use_cases array.")
    if len(items) > 256:
        raise ValueError("Use-case JSON may contain at most 256 use cases.")

    projects = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each use case must be a JSON object.")
        projects.append(_project_from_payload(state, item))

    state.projects = projects
    _sync_aggregate_distribution(state)
    return len(projects)


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_json_compatible(item) for item in value)
    return value


def serialize_scenario(state_a: PlannerState, state_b: Optional[PlannerState]) -> dict[str, Any]:
    """Return a versioned, complete A/B planner scenario."""
    panel_a = _json_compatible(asdict(state_a))
    panel_a.pop("revision", None)
    panel_b = _json_compatible(asdict(state_b)) if state_b is not None else None
    if panel_b is not None:
        panel_b.pop("revision", None)
    return {
        "type": "gpullm-scenario",
        "version": 2,
        "panel_a": panel_a,
        "panel_b": panel_b,
    }


def _scenario_float(raw: dict, key: str, default: float, lo: float, hi: float) -> float:
    try:
        value = float(raw.get(key, default))
    except (TypeError, ValueError, OverflowError):
        value = default
    if not math.isfinite(value):
        value = default
    return min(max(value, lo), hi)


def _scenario_int(raw: dict, key: str, default: int, lo: int, hi: int) -> int:
    try:
        value = int(raw.get(key, default))
    except (TypeError, ValueError, OverflowError):
        value = default
    return min(max(value, lo), hi)


def _scenario_spec_method(model_key: str, raw: Any) -> str:
    method = str(raw or "off")
    if method == "off":
        return "off"
    model = MODELS.get(model_key)
    if model is None:
        return "off"
    if method == "ngram":
        # ngram needs no draft weights: available on any plain text model.
        if not model.is_asr_model and not model.is_embedding_model:
            return "ngram"
        return "off"
    profiles = getattr(model, "speculative_profiles", ()) or ()
    if method in {getattr(p, "method", "") for p in profiles}:
        return method
    return "off"


def _scenario_dist(raw: Any, expected: int, fallback: list[int]) -> list[int]:
    if not isinstance(raw, list):
        return list(fallback)
    values = []
    for idx in range(expected):
        try:
            value = int(raw[idx]) if idx < len(raw) else 0
        except (TypeError, ValueError):
            value = 0
        values.append(min(max(value, 0), 1_000_000))
    return values if any(values) else list(fallback)


def _restore_pools(state: PlannerState, payload: dict) -> dict[str, int]:
    gpu_rows = payload.get("gpus", [])
    if not isinstance(gpu_rows, list) or len(gpu_rows) > MAX_GPU_POOLS:
        raise ValueError(f"A scenario panel may contain at most {MAX_GPU_POOLS} GPU pools.")
    uid_map: dict[str, int] = {}
    state.gpus = []
    for row in gpu_rows:
        if not isinstance(row, dict) or row.get("gpu_type") not in GPUS:
            raise ValueError("Scenario contains an invalid GPU pool.")
        gpu_type = str(row["gpu_type"])
        raw_count = row.get("count", 1)
        try:
            count = int(raw_count)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("GPU count must be a positive whole number.") from None
        if (
            isinstance(raw_count, bool)
            or count < 1
            or count > MAX_GPUS_PER_POOL
            or (isinstance(raw_count, float) and raw_count != count)
        ):
            raise ValueError(f"GPU count must be between 1 and {MAX_GPUS_PER_POOL}.")
        count = normalize_gpu_count(gpu_type, count)
        new_uid = _next_uid()
        old_uid = str(row.get("uid", new_uid))
        if old_uid in uid_map:
            raise ValueError("Scenario GPU pool identifiers must be unique.")
        uid_map[old_uid] = new_uid
        country = str(row.get("country", "FR"))
        if country not in COUNTRIES:
            country = "FR"
        state.gpus.append(
            GpuPool(
                new_uid,
                gpu_type,
                count,
                _scenario_float(
                    row,
                    "cost_per_gpu_hour",
                    GPUS[gpu_type].default_tco_per_gpu_hour,
                    0.0,
                    1_000_000.0,
                ),
                country,
                _scenario_int(row, "gpus_per_machine", 0, 0, 1024),
                _scenario_float(row, "network_gbps_per_gpu", 0.0, 0.0, 3200.0),
            )
        )

    return uid_map


def _restore_assignments(state: PlannerState, payload: dict, uid_map: dict[str, int]) -> None:
    model_rows = payload.get("models", [])
    if not isinstance(model_rows, list) or len(model_rows) > 512:
        raise ValueError("A scenario panel may contain at most 512 model assignments.")
    state.models = []
    for row in model_rows:
        if not isinstance(row, dict):
            raise ValueError("Scenario contains an invalid model assignment.")
        raw_model_key = str(row.get("model_key", ""))
        model_key = MODEL_KEY_ALIASES.get(raw_model_key, raw_model_key)
        if model_key not in MODELS:
            archived = ARCHIVED_MODELS.get(raw_model_key)
            if archived is not None:
                raise ValueError(
                    f"Scenario model {archived.name} is archived; replace it with "
                    f"{archived.replaced_by} after reviewing the new hardware footprint."
                )
            raise ValueError("Scenario contains an invalid model assignment.")
        gpu_uid = uid_map.get(str(row.get("gpu_uid")))
        pool = state.find_gpu(gpu_uid) if gpu_uid is not None else None
        if pool is None:
            raise ValueError("Every scenario model must reference a valid GPU pool.")
        available = max(0, pool.count - state.used_gpu_for_pool(pool.uid))
        gpu_count = min(_scenario_int(row, "gpu_count", 0, 0, pool.count), available)
        assignment = ModelAssignment(
            _next_uid(),
            model_key,
            pool.uid,
            gpu_count,
            _scenario_int(row, "tp", 1, 1, max(1, gpu_count)),
            _scenario_int(row, "dp", 1, 1, max(1, gpu_count)),
            normalize_precision(str(row.get("prec", "bf16"))),
            _scenario_int(row, "pp", 1, 1, max(1, gpu_count)),
            _scenario_int(row, "prefill_tp", 1, 1, max(1, gpu_count)),
            _scenario_int(row, "prefill_pp", 1, 1, max(1, gpu_count)),
            _scenario_int(row, "prefill_dp", 1, 1, max(1, gpu_count)),
            _scenario_spec_method(model_key, row.get("spec_method", "off")),
            _scenario_int(row, "spec_k", 0, 0, 32),
            artifact_id=str(row.get("artifact_id", "")),
            execution_backend=str(row.get("execution_backend", "legacy")),
            kv_precision=str(row.get("kv_precision", "legacy")),
            recurrent_precision=str(row.get("recurrent_precision", "legacy")),
            serving_runtime=str(row.get("serving_runtime", "generic")),
            runtime_version=str(row.get("runtime_version", "")),
        )
        state.models.append(assignment)


def _restore_settings(state: PlannerState, payload: dict) -> None:
    for key, default, lo, hi in (
        ("mu", 0.90, 0.01, 1.0),
        ("profiled_non_kv_gb", 4.0, 0.0, 4096.0),
        ("kv_slack", 0.02, 0.0, 1.0),
        ("moe_imbalance", 1.15, 0.1, 10.0),
        ("shortcut_overlap", 0.0, 0.0, 1.0),
        ("pd_interference", 0.0, 0.0, 1.0),
        ("spec_acceptance", 0.0, 0.0, 0.99),
        ("prefill_bw_eff", 0.80, 0.01, 1.0),
        ("prefill_comp_eff", 0.75, 0.01, 1.0),
        ("prefill_overhead", 0.08, 0.0, 1.0),
        ("prefill_paged_oh", 0.10, 0.0, 1.0),
        ("prefill_ar_overlap", 0.30, 0.0, 1.0),
        ("decode_bw_eff", 0.80, 0.01, 1.0),
        ("decode_comp_eff", 0.75, 0.01, 1.0),
        ("decode_overhead", 0.08, 0.0, 1.0),
        ("decode_paged_oh", 0.10, 0.0, 1.0),
        ("decode_ar_overlap", 0.30, 0.0, 1.0),
    ):
        setattr(state, key, _scenario_float(payload, key, default, lo, hi))
    state.decode_sched_budget = _scenario_int(payload, "decode_sched_budget", 16384, 1, 10_000_000)
    state.task_il = _scenario_int(payload, "task_il", 2048, 1, 10_000_000)
    state.task_ol = _scenario_int(payload, "task_ol", 32, 0, 10_000_000)
    state.in_dist = _scenario_dist(
        payload.get("in_dist"), len(INPUT_BUCKETS), list(DIST_PRESETS["Chat"]["in"])
    )
    state.out_dist = _scenario_dist(
        payload.get("out_dist"), len(OUTPUT_BUCKETS), list(DIST_PRESETS["Chat"]["out"])
    )
    state.embedding_doc_dist = _scenario_dist(
        payload.get("embedding_doc_dist"),
        len(EMBEDDING_DOC_BUCKETS),
        list(EMBEDDING_DOC_PRESETS["Doc"]),
    )
    state.in_pre = (
        str(payload.get("in_pre", "Chat")) if payload.get("in_pre") in DIST_PRESETS else ""
    )
    state.out_pre = (
        str(payload.get("out_pre", "Chat")) if payload.get("out_pre") in DIST_PRESETS else ""
    )
    state.embedding_doc_pre = (
        str(payload.get("embedding_doc_pre"))
        if payload.get("embedding_doc_pre") in EMBEDDING_DOC_PRESETS
        else ""
    )
    state.mode = normalize_plot_mode(payload.get("mode"))
    state.projection_day_shape = normalize_day_shape(payload.get("projection_day_shape"))
    state.corpo_cloud = normalize_corpo_cloud(payload.get("corpo_cloud"))
    state.projection_include_latent = bool(payload.get("projection_include_latent", True))
    state.company_size = _scenario_int(payload, "company_size", 100, 1, 10_000_000)
    state.tech_savviness = (
        str(payload.get("tech_savviness"))
        if payload.get("tech_savviness") in ("low", "typical", "high")
        else "typical"
    )
    # Scenarios saved before the switch existed were built with cloud fallback on.
    state.cloud_enabled = bool(payload.get("cloud_enabled", True))
    state.price_driven_demand = bool(payload.get("price_driven_demand", False))
    state.auto_mode = bool(payload.get("auto_mode", False))
    state.auto_strategy = normalize_auto_strategy(payload.get("auto_strategy"))
    excluded = payload.get("auto_excluded", [])
    state.auto_excluded = (
        [str(key) for key in excluded if key in MODELS] if isinstance(excluded, list) else []
    )


def deserialize_planner_state(payload: Any) -> PlannerState:
    """Validate and reconstruct one panel from a scenario payload."""
    validate_import_payload(payload)
    if not isinstance(payload, dict):
        raise ValueError("Each scenario panel must be a JSON object.")
    state = PlannerState()

    use_case_defs = payload.get("use_case_defs")
    if isinstance(use_case_defs, list):
        if len(use_case_defs) > 256:
            raise ValueError("A scenario may contain at most 256 use-case definitions.")
        replace_use_case_defs(state, {"use_cases": use_case_defs})

    # Read before the projects: legacy payloads carry one portfolio day shape that
    # each use case inherits.
    state.projection_day_shape = normalize_day_shape(payload.get("projection_day_shape"))
    projects = payload.get("projects", [])
    if not isinstance(projects, list) or len(projects) > 256:
        raise ValueError("A scenario panel may contain at most 256 use cases.")
    replace_project_set(state, {"use_cases": projects})

    uid_map = _restore_pools(state, payload)
    _restore_assignments(state, payload, uid_map)
    _restore_settings(state, payload)
    # Ignore the legacy user-controlled panel rate and derive the portfolio
    # value from the imported use-case priors.
    _sync_aggregate_distribution(state)
    # Construction/normalization writes are not user mutations. New imported
    # state starts at zero; replace_scope_states advances it past the old state.
    normalize_projects(state)
    for assignment in state.models:
        normalize_assignment_spec(assignment)
    state.revision = 0
    return state


def deserialize_scenario(payload: Any) -> tuple[PlannerState, Optional[PlannerState]]:
    if not isinstance(payload, dict) or payload.get("type") != "gpullm-scenario":
        raise ValueError("Scenario JSON must have type 'gpullm-scenario'.")
    if type(payload.get("version")) is not int or payload.get("version") not in (1, 2):
        raise ValueError("Unsupported scenario version.")
    state_a = deserialize_planner_state(payload.get("panel_a"))
    panel_b = payload.get("panel_b")
    state_b = deserialize_planner_state(panel_b) if panel_b is not None else None
    return state_a, state_b
