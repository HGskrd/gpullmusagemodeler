"""Cross-layer invariants for the planner's independently usable modules."""

from dataclasses import replace

import pytest

from application.mutations import set_setting
from data import GPUS, MODELS
from data.catalog import collect_models, validate_catalog
from deployment import ParallelLayout
from domain.assignments import GpuPool
from domain.configuration import PlannerState
from engine.market.allocation import _book_hours, _classify_unserved
from engine.placement.resolution import evaluate_deployment, resolve_deployment
from planner_service import add_model, change_artifact
from presentation.model_cards import get_model_info
from scenarios import serialize_scenario
from web.cache import scenario_fingerprint


def test_catalog_validation_rejects_duplicate_and_invalid_identities():
    family = {"l8": MODELS["l8"]}
    with pytest.raises(ValueError, match="Duplicate"):
        collect_models({}, family, family)
    with pytest.raises(ValueError, match="identity"):
        validate_catalog({"wrong": MODELS["l8"]}, {}, {}, {})
    with pytest.raises(ValueError, match="acquisition"):
        validate_catalog({}, {"H100": replace(GPUS["H100"], count_multiple=0)}, {}, {})


def test_failed_commands_leave_export_revision_and_fingerprint_unchanged():
    state = PlannerState(gpus=[GpuPool(1, "H100", 8)])
    add_model(state, "l8")
    am = state.models[0]

    def snapshot():
        return serialize_scenario(state, None), state.revision, scenario_fingerprint(state)

    before = snapshot()
    with pytest.raises(ValueError):
        change_artifact(state, am.uid, {"artifact_id": am.artifact_id, "kv_precision": "invalid"})
    with pytest.raises(ValueError):
        set_setting(state, "mu", float("nan"))
    assert snapshot() == before


@pytest.mark.parametrize(
    "model", ["l8", "granite-4.0-1b-speech", "granite-switch-4.1-8b-decision", "bge-m3"]
)
def test_layout_memory_and_card_have_one_physical_fit(model):
    state = PlannerState(gpus=[GpuPool(1, "H100", 8)])
    add_model(state, model)
    am = state.models[0]
    result = evaluate_deployment(state, am, state.gpus[0].gpu)
    assert result.physical_issue is None
    deployed = resolve_deployment(state)
    assert deployed.decode[0].layout == deployed.prefill[0].layout == result.layout
    assert result.layout.gpu_count == am.gpu_count
    assert result.layout == ParallelLayout(am.tp, am.pp, am.dp)
    assert get_model_info(state, am)["mem"] == result.decode_memory
    am.prefill_pp += 1
    state.touch()
    assert evaluate_deployment(state, am, state.gpus[0].gpu).physical_issue.label == "no layout"
    assert not resolve_deployment(state).decode
    assert not get_model_info(state, am)["fits"]


@pytest.mark.parametrize("batch", [True, False])
def test_hourly_booking_conserves_useful_and_actual_volume(batch):
    supply = dict(remaining_h=[1 / 24] * 24, used_fraction=0, served_tokens=0)
    candidate = dict(
        me=supply,
        effective_pm=1,
        shape_daily_cap=2400,
        token_mult=2,
        success_rate=0.5,
        shape_internal_pm=0.5,
        tokens_per_task=0,
    )
    booking = _book_hours([candidate], 2000, None if batch else [1] + [0] * 23, False, 0, False, 1)
    assert booking.served == pytest.approx(1200 if batch else 50)
    assert supply["served_tokens"] == pytest.approx(booking.served * 2)
    assert sum(supply["remaining_h"]) + supply["used_fraction"] == pytest.approx(1)
    missing = _classify_unserved(2000, booking.served, False, booking.affordable, False, 1, 1)
    assert booking.served + sum(missing) == pytest.approx(2000)
