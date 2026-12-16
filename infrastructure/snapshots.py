"""Infrastructure snapshots."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from typing import Optional

from data import GPUS, MODELS, PROJECT_PRESETS
from domain.configuration import PlannerState
from domain.projects import _normalize_use_case_def


def _json_default(obj):
    if isinstance(obj, (frozenset, set)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _json_dump(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


def _serialize_state(state: Optional[PlannerState]) -> Optional[dict]:
    if state is None:
        return None
    payload = asdict(state)
    payload.pop("revision", None)
    return payload


def _gpu_summary(state: Optional[PlannerState]) -> str:
    if state is None or not state.gpus:
        return ""
    return ", ".join(f"{gp.count}x {GPUS[gp.gpu_type].name}" for gp in state.gpus)


def _model_summary(state: Optional[PlannerState]) -> str:
    if state is None or not state.models:
        return ""
    return ", ".join(
        f"{MODELS[a.model_key].name} ({a.gpu_count} GPU, {a.prec.upper()}, D {a.tp}/{a.pp}/{a.dp})"
        for a in state.models
    )


def _state_summary(state: Optional[PlannerState]) -> dict:
    if state is None:
        return {
            "mode": None,
            "gpu_summary": "",
            "model_summary": "",
            "gpu_pool_count": 0,
            "model_count": 0,
        }
    return {
        "mode": state.mode,
        "gpu_summary": _gpu_summary(state),
        "model_summary": _model_summary(state),
        "gpu_pool_count": len(state.gpus),
        "model_count": len(state.models),
    }


def _builtin_use_case_forms() -> dict[str, frozenset]:
    """Map each preset key to the JSON-normalized forms of its built-in def.

    Live states carry defs normalized by state.normalize_use_case_defs, which
    coerces numbers and fills default keys, so an unmodified preset def can
    appear in either its raw (data.py) or normalized form; accept both.
    """
    forms: dict[str, set] = {}
    for preset in PROJECT_PRESETS:
        key = str(preset.get("key", ""))
        if not key:
            continue
        bucket = forms.setdefault(key, set())
        bucket.add(_json_dump(preset))
        bucket.add(_json_dump(_normalize_use_case_def(copy.deepcopy(preset))))
    return {key: frozenset(values) for key, values in forms.items()}


_BUILTIN_USE_CASE_FORMS = _builtin_use_case_forms()


def _slim_panel_state(panel: Optional[dict]) -> Optional[dict]:
    """Drop use_case_defs entries identical to a built-in PROJECT_PRESETS def.

    Every state embeds the full use-case library -- by default all ten
    PROJECT_PRESETS -- so each snapshot row repeated the same preset dicts per
    panel. Entries whose JSON-normalized content matches a built-in form are
    omitted from the stored row and reattached on read by
    _restore_panel_state; custom or modified defs are always kept.
    """
    if panel is None:
        return None
    defs = panel.get("use_case_defs")
    if not isinstance(defs, list):
        return panel
    kept, omitted = [], []
    for entry in defs:
        key = str(entry.get("key", "")) if isinstance(entry, dict) else ""
        forms = _BUILTIN_USE_CASE_FORMS.get(key)
        if forms and _json_dump(entry) in forms:
            omitted.append(key)
        else:
            kept.append(entry)
    return dict(panel, use_case_defs=kept, _omitted_use_case_defs=omitted)


def _restore_panel_state(panel: Optional[dict]) -> Optional[dict]:
    """Restore only explicitly omitted defaults; keep user deletions intact.

    Legacy snapshots did not distinguish omissions from deletions, so they
    retain the legacy reconstruction policy. New rows record omitted keys.
    """
    if panel is None:
        return None
    defs = panel.get("use_case_defs")
    if not isinstance(defs, list):
        return panel
    present = {str(entry.get("key", "")) for entry in defs if isinstance(entry, dict)}
    # Legacy rows lack metadata; their original deletions cannot be inferred.
    omitted = panel.get("_omitted_use_case_defs")
    missing = [
        preset
        for preset in PROJECT_PRESETS
        if str(preset.get("key", "")) not in present
        and (omitted is None or str(preset.get("key", "")) in omitted)
    ]
    restored = dict(panel)
    restored.pop("_omitted_use_case_defs", None)
    restored["use_case_defs"] = [copy.deepcopy(preset) for preset in missing] + defs
    return restored
