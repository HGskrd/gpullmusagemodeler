"""Pool machine shape (GPUs per machine, network) and shared prefill/decode layouts."""

from data import GPUS
from placement import retune_models
from planner_service import add_model
from presentation.econ import econ_payload
from presentation.model_cards import get_model_info, tech_scorecard
from presentation.placement_view import (
    machine_controls,
    machine_options,
    placement_view,
    pool_placement_view,
)
from state import PlannerState, add_gpu, change_gpu_qty, pool_gpu, set_gpu_machines, set_model_strat


def _deepseek_on_16_rtx_pro() -> PlannerState:
    s = PlannerState()
    add_gpu(s, "RTXPRO6000_BSE", 16)
    add_model(s, "deepseek-v4.1-flash")
    s.models[0].gpu_count = 16
    retune_models(s, preserve_existing=False)
    return s


def test_pool_without_override_uses_catalog_gpu():
    s = _deepseek_on_16_rtx_pro()
    assert s.gpus[0].gpu is GPUS["RTXPRO6000_BSE"]
    assert s.gpus[0].machine_count == 2


def test_underfilled_pool_uses_available_gpus_for_automatic_machine_size():
    state = PlannerState()
    add_gpu(state, "RTXPRO6000_BSE", 3)
    pool = state.gpus[0]
    controls = machine_controls(state, pool)
    assert controls["sizes"] == [1, 2, 3]
    assert controls["default_size"] == pool.machine_size == 3
    assert controls["shape_labels"][3] == "1 × 3 GPU"
    assert pool.gpus_per_machine == 0

    change_gpu_qty(state, pool.uid, 5)
    assert pool.gpu is GPUS["RTXPRO6000_BSE"]


def test_shape_labels_show_populated_gpus_when_machines_are_partial():
    state = PlannerState()
    add_gpu(state, "RTXPRO6000_BW_WS", 6)
    pool = state.gpus[0]
    controls = machine_controls(state, pool)
    assert controls["shape_labels"][controls["default_size"]] == "1 × 4 + 1 × 2 GPU"

    set_gpu_machines(state, pool.uid, 8, 0.0)
    controls = machine_controls(state, pool)
    assert pool.machine_size == 8
    assert controls["shape_labels"][8] == "1 × 6 GPU (8 slots)"


def test_workstation_pool_offers_one_machine_for_six_or_eight_gpus():
    for count in (6, 8):
        state = PlannerState()
        add_gpu(state, "RTXPRO6000_BW_WS", count)
        pool = state.gpus[0]
        assert count in machine_controls(state, pool)["sizes"]
        set_gpu_machines(state, pool.uid, count, 0.0)
        assert pool.machine_count == 1


def test_override_sets_node_size_and_caps_network_at_peer_bandwidth():
    base = GPUS["RTXPRO6000_BSE"]
    g = pool_gpu("RTXPRO6000_BSE", 4, 400.0)
    assert g.node_size == 4
    assert g.inter_node_bw == 50e9
    # 800 Gb/s = 100 GB/s exceeds the card's 64 GB/s PCIe peer path.
    capped = pool_gpu("RTXPRO6000_BSE", 0, 800.0)
    assert capped.node_size == base.node_size
    assert capped.inter_node_bw == base.scale_up_collective_bw


def test_machine_shape_change_retunes_layout_within_one_machine():
    s = _deepseek_on_16_rtx_pro()
    # Constrain the inter-machine link explicitly. With broader expert
    # reads, cross-machine TP can win at the default 200 Gb/s.
    set_gpu_machines(s, s.gpus[0].uid, 4, 25.0)
    retune_models(s, preserve_existing=False)
    am = s.models[0]
    assert am.tp * am.pp <= 4


def test_layout_picker_sets_both_phases_and_keeps_capacity():
    s = _deepseek_on_16_rtx_pro()
    am = s.models[0]
    set_model_strat(s, am.uid, 4, 4, 1, "both")
    assert (am.tp, am.pp, am.dp) == (am.prefill_tp, am.prefill_pp, am.prefill_dp) == (4, 4, 1)
    assert tech_scorecard(s, econ_payload(s))[0]["capacity"] > 0


def test_shape_grid_deltas_are_relative_to_deployed_layout():
    s = _deepseek_on_16_rtx_pro()
    am = s.models[0]
    set_model_strat(s, am.uid, 4, 4, 1, "both")
    mo = machine_options(s, s.gpus[0])
    cur = mo["current"]
    assert cur["own_layouts"] == "TP4×PP4"
    assert not cur["own_is_pick"]
    assert cur["tps"] > cur["own_tps"]
    assert abs(cur["delta"] - (cur["tps"] / cur["own_tps"] - 1)) < 1e-9


def test_machine_map_marks_split_copies_and_single_machine():
    s = _deepseek_on_16_rtx_pro()
    am = s.models[0]
    set_model_strat(s, am.uid, 4, 4, 1, "both")
    pv = placement_view(s, get_model_info(s, am))
    assert pv["cur"]["span"] == 2 and pv["cur"]["partners"] == ["M2", "M1"]
    set_model_strat(s, am.uid, 8, 1, 2, "both")
    pv = placement_view(s, get_model_info(s, am))
    assert pv["cur"]["span"] == 1 and pv["cur"]["partners"] == ["", ""]


def test_pool_placement_view_packs_multiple_models_and_free_slots():
    state = PlannerState()
    add_gpu(state, "RTXPRO6000_BW_WS", 6)
    set_gpu_machines(state, state.gpus[0].uid, 6, 0.0)
    add_model(state, "l8")
    add_model(state, "g31")
    # Assign 2 GPUs to l8 (TP1xDP2) and 2 GPUs to g31 (TP2), leaving 2 free.
    state.models[0].gpu_count = 2
    set_model_strat(state, state.models[0].uid, 1, 1, 2, "both")
    state.models[1].gpu_count = 2
    set_model_strat(state, state.models[1].uid, 2, 1, 1, "both")
    ppv = pool_placement_view(state, state.gpus[0])
    assert ppv is not None
    assert ppv["n_machines"] == 1
    assert ppv["used_gpus"] == 4
    assert ppv["free_gpus"] == 2
    assert not ppv["any_span"]
    slots = ppv["machines"][0]["slots"]
    assert len(slots) == 6
    assert [s["model_key"] if s else None for s in slots] == ["l8", "l8", "g31", "g31", None, None]
    assert slots[1]["copy_start"] is True
    assert slots[3]["copy_start"] is False
    groups = ppv["machines"][0]["groups"]
    assert [(g["count"], g["tag"], g["is_free"]) for g in groups] == [
        (1, "#1", False),
        (1, "#2", False),
        (2, "TP2", False),
        (2, "", True),
    ]


def test_pool_placement_view_flags_cross_machine_spanning_copy():
    state = _deepseek_on_16_rtx_pro()
    am = state.models[0]
    set_model_strat(state, am.uid, 4, 4, 1, "both")
    ppv = pool_placement_view(state, state.gpus[0])
    assert ppv is not None
    assert ppv["n_machines"] == 2
    assert ppv["any_span"] is True
    assert [m["partners"] for m in ppv["machines"]] == ["M2", "M1"]
    assert ppv["machines"][0]["link_next"] == {"kind": "pp", "label": "PP →"}
    assert ppv["machines"][0]["hot_kind"] == "pp"


def test_pool_packs_whole_assignments_across_unequal_machines():
    from state import GpuPool, ModelAssignment

    pool = GpuPool(1, "RTXPRO6000_BW_WS", 21, gpus_per_machine=16)
    models = [
        ModelAssignment(i, "mistral-5-nano", 1, tp * dp, tp, dp, "mxfp4")
        for i, (tp, dp) in enumerate([(1, 1), (2, 1), (4, 1), (2, 3), (8, 1)], 2)
    ]
    for order in (models, models[::-1]):
        state = PlannerState(gpus=[pool], models=order)
        view = pool_placement_view(state, pool)
        assert not view["any_span"] and not view["any_ep_cross"]
        assert view["free_gpus"] == 0
        assert [row["gpu_count"] for row in view["models"]] == [a.gpu_count for a in order]
        first, last = view["machines"]
        assert first["link_next"] is None
        assert {slot["uid"] for slot in first["slots"]} == {3, 5, 6}
        assert {slot["uid"] for slot in last["slots"]} == {2, 4}
        assert [slot["rank"] for slot in first["slots"] if slot["uid"] == 6] == list(range(8))

    pool.gpus_per_machine = 4
    view = pool_placement_view(PlannerState(gpus=[pool], models=models), pool)
    assert view["any_span"] and view["any_ep_cross"]
    assert [row["span"] for row in view["models"]] == [1, 1, 1, 1, 2]
    assert sum(bool(machine["link_next"]) for machine in view["machines"]) == 1


def test_pool_retries_greedy_packing_and_splits_replicas_before_stages():
    from engine.placement.hosts import _fit_groups, pack_pool
    from state import ModelAssignment

    # Largest first would leave two single slots for the last pair.
    widths = [6, 5, 3, 2, 2, 2]
    packed = _fit_groups([10, 10], widths)
    assert packed is not None
    assert sum(w for w, mi in zip(widths, packed, strict=True) if mi == 0) == 10
    models = [
        ModelAssignment(1, "l8", 1, 2, 2, 1, "bf16"),
        ModelAssignment(2, "l8", 1, 8, 4, 2, "bf16"),
    ]
    assert pack_pool([5, 5, 2], models) == [[2, 2], [0] * 4 + [1] * 4]
    # A single TP group wider than either machine still spans the network.
    assert pack_pool([3, 1], [ModelAssignment(1, "l8", 1, 4, 4, 1, "bf16")]) == [[0, 0, 0, 1]]


def test_nvlink_bridge_domain_does_not_expand_with_gpus_per_machine():
    from data import MODELS
    from domain.efficiency import EfficiencyParams
    from engine.inference.communication import communication_breakdown, link_cost
    from engine.inference.prefill import compute_prefill

    nvl8 = pool_gpu("H200_NVL", 8, 0.0)
    nvl4 = GPUS["H200_NVL"]
    sxm8 = GPUS["H200"]
    assert nvl8.node_size == 8
    assert nvl8.effective_scale_up_domain == 4
    assert nvl8.tp_collective_bw(4) == 450e9
    assert nvl8.tp_collective_bw(8) == 64e9
    assert nvl8.tp_collective_bw(16) == nvl8.inter_node_bw

    eff = EfficiencyParams()
    assert link_cost(nvl8, False, eff, tp=4) == (0.65, 3e-6, 0.30)
    assert link_cost(nvl8, False, eff, tp=8) == (0.65, 6e-6, 0.15)

    m = MODELS["mistral-5-flash"]
    c_nvl8_tp8 = communication_breakdown(m, 8, 1, 32, 4096, nvl8, eff)
    c_sxm8_tp8 = communication_breakdown(m, 8, 1, 32, 4096, sxm8, eff)
    c_nvl4_tp8 = communication_breakdown(m, 8, 1, 32, 4096, nvl4, eff)
    assert not c_nvl8_tp8.tp_cross_node
    assert c_nvl8_tp8.tp_cross_scale_up_domain
    assert not c_sxm8_tp8.tp_cross_scale_up_domain
    assert c_sxm8_tp8.dense_tp < c_nvl8_tp8.dense_tp < c_nvl4_tp8.dense_tp

    # Cross-bridge PP within an 8-GPU H200 NVL server also falls back to PCIe.
    c_nvl8_pp2 = communication_breakdown(m, 4, 2, 32, 4096, nvl8, eff)
    c_sxm8_pp2 = communication_breakdown(m, 4, 2, 32, 4096, sxm8, eff)
    assert c_nvl8_pp2.pp_boundary > c_sxm8_pp2.pp_boundary

    # Prefill on 8x H200 NVL TP8 sits between SXM NVSwitch and cross-node NIC.
    pf_sxm = compute_prefill(m, 8, 1, 1, 1, 4096, sxm8, 0.9, 4.0, "mxfp4", eff, None, 4096)
    pf_nvl8 = compute_prefill(m, 8, 1, 1, 1, 4096, nvl8, 0.9, 4.0, "mxfp4", eff, None, 4096)
    pf_nvl4 = compute_prefill(m, 8, 1, 1, 1, 4096, nvl4, 0.9, 4.0, "mxfp4", eff, None, 4096)
    assert pf_sxm and pf_nvl8 and pf_nvl4
    assert pf_sxm.tps > pf_nvl8.tps > pf_nvl4.tps

    # H100 NVL caps at 2-way NVLink, and SXM H200 caps at 8-way NVSwitch.
    h100_nvl8 = pool_gpu("H100_NVL", 8, 0.0)
    assert h100_nvl8.effective_scale_up_domain == 2
    assert h100_nvl8.tp_collective_bw(2) == 300e9
    assert h100_nvl8.tp_collective_bw(4) == 64e9
    sxm16 = pool_gpu("H200", 16, 0.0)
    assert sxm16.effective_scale_up_domain == 8
    assert sxm16.tp_collective_bw(8) == 450e9
    assert sxm16.tp_collective_bw(16) == 64e9

    # Planner card alerts surface the cross-bridge PCIe fallback explicitly.
    state = PlannerState()
    add_gpu(state, "H200_NVL", 8)
    set_gpu_machines(state, state.gpus[0].uid, 8, 0.0)
    add_model(state, "mistral-5-flash")
    am = state.models[0]
    am.gpu_count = 8
    set_model_strat(state, am.uid, 8, 1, 1, "both")
    info = get_model_info(state, am)
    assert any("4-GPU scale-up bridge" in alert for alert in info["alerts"])
