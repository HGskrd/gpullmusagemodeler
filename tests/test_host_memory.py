"""Host tables follow the owning layer, once per copy, across memory domains."""

from dataclasses import replace

import pytest

from data import GPUS, MODELS, default_artifact_id
from domain.efficiency import EfficiencyParams
from engine.inference.decode import compute_decode_capacity
from engine.inference.memory import compute_memory
from engine.inference.prefill import compute_prefill
from engine.inference.strategies import valid_strategies
from engine.placement.addition import no_fit_reason, plan_model_add
from engine.placement.resolution import resolve_deployment
from presentation.model_cards import get_model_info
from presentation.placement_view import placement_view, pool_placement_view
from presentation.reports import format_projection_report
from state import GpuPool, ModelAssignment, PlannerState

QWEN = "qwen4-35b-a3b"
HY4 = "hy4-flash"
FLASH = ("deepseek-v4.1-flash", "deepseek-v4.1-flash-1214")
SPARK = "DGX_SPARK"


def scenario(key, prec, gpu=SPARK, *, tp=1, pp=1, dp=1):
    count = tp * pp * dp
    am = ModelAssignment(
        902,
        key,
        901,
        count,
        tp,
        dp,
        prec,
        pp=pp,
        artifact_id=default_artifact_id(MODELS[key], prec),
        execution_backend="auto",
        kv_precision="auto",
        recurrent_precision="auto",
    )
    return PlannerState(gpus=[GpuPool(901, gpu, count)], models=[am]), am


@pytest.mark.parametrize(
    "key,prec,gpu,before_kv",
    [
        (HY4, "nvfp4", SPARK, 218_832_818_496),
        (QWEN, "fp8", "MAC_MINI_M4_PRO_48", 63_244_425_210),
        (QWEN, "fp8", "MAC_MINI_M4_PRO", 63_244_425_210),
        (QWEN, "fp8", "RTX_SPARK_ASUS_GR1X_64", 63_244_425_210),
        (QWEN, "bf16", SPARK, 115_929_274_360),
        (QWEN, "bf16", "JETSON_AGX_THOR", 115_929_274_360),
        (QWEN, "bf16", "RTX_SPARK_MSI_EDGEMESA_128", 115_929_274_360),
        (QWEN, "bf16", "RYZEN_AI_MAX_395_128", 115_929_274_360),
    ],
)
def test_unified_host_tables_cannot_escape_physical_cap(key, prec, gpu, before_kv):
    state, am = scenario(key, prec, gpu)
    m, g = am.model, GPUS[gpu]
    assert g.unified_memory and m.gpu_weight_bytes(prec) + 4e9 < g.mem * 0.9
    assert m.gpu_weight_bytes(prec) + m.host_weight_bytes(prec) + 4e9 == before_kv
    assert before_kv > g.system_memory_gb * 0.9e9
    assert not valid_strategies(m, 1, g, 0.9, 4, prec)
    assert compute_memory(m, 1, 1, g, 0.9, 4, prec, EfficiencyParams()) is None
    info = get_model_info(state, am)
    assert not info["runnable"] and info["max_slots"] == info["prefill_max_batch"] == 0
    assert "unified memory" in info["issue"].detail


@pytest.mark.parametrize("key", FLASH)
@pytest.mark.parametrize("tp,pp", [(1, 3), (1, 4), (2, 2), (4, 1)])
def test_explicit_native_flash_fails_without_nvme(key, tp, pp):
    state, am = scenario(key, "mxfp4", tp=tp, pp=pp)
    m, g = am.model, GPUS[SPARK]
    assert not m.tensorfold
    assert not valid_strategies(m, am.gpu_count, g, 0.9, 4, am.prec)
    assert not resolve_deployment(state).decode
    assert (
        compute_prefill(m, tp, pp, 1, 1, 128, g, 0.9, 4, am.prec, state.prefill_efficiency) is None
    )
    assert (
        compute_decode_capacity(
            m, tp, pp, 1, g, 0.9, 4, am.prec, state.in_dist, state.out_dist, state.decode_efficiency
        )
        == 0
    )
    machines = pool_placement_view(state, state.gpus[0])["machines"]
    # Layers 1 and 14 land together for PP1/2, separately for PP3/4.
    expected = [101.3790162, 101.3790162] if pp >= 3 else [202.7580324]
    assert [row["host_gb"] for row in machines] == pytest.approx(
        expected + [0] * (tp * pp - len(expected))
    )
    report = format_projection_report(state, None)
    assert "unified memory" in report and "outside VRAM" not in report
    assert "doesn't fit" in report


def test_smaller_mac_reports_both_parts_of_the_rejected_weight_budget():
    state = PlannerState(gpus=[GpuPool(901, "MAC_MINI_M4_PRO_48", 1)])
    assert not plan_model_add(state, MODELS[QWEN])
    reason = no_fit_reason(state, MODELS[QWEN])
    assert "59.2 GB including 20.5 GB of host tables" in reason
    assert "39.2 GB of unified memory" in reason


def test_fp8_kv_and_report_charge_the_selected_table_once():
    state, am = scenario(QWEN, "fp8")
    info = get_model_info(state, am)
    assert info["runnable"]
    for phase in ("prefill", "decode"):
        mem = info[f"{phase}_mem"]
        assert mem.weights == 38_763_966_458
        assert mem.shared_host_charge == 20_480_458_752
        assert mem.kv_reserved == 51_955_574_790
        assert mem.kv_budget == mem.kv_reserved * (
            1 - getattr(state, f"{phase}_efficiency").kv_slack
        )
    report = format_projection_report(state, None)
    assert "Shared tables reduce KV space by 20.480 GB" in report
    assert "outside VRAM" not in report
    # Ryzen can place this table outside the 96 GB GPU aperture. Its extra
    # physical capacity cannot enlarge the GPU cache past that aperture.
    ryzen = GPUS["RYZEN_AI_MAX_395_128"]
    mem = compute_memory(am.model, 1, 1, ryzen, 0.9, 4, am.prec, EfficiencyParams())
    assert mem.shared_host_charge == 0
    assert mem.kv_reserved == 96e9 * 0.9 - 4e9 - 38_763_966_458


def test_unified_memory_uses_the_owning_stage_and_does_not_shard_tables_over_tp():
    state, am = scenario(HY4, "nvfp4", pp=2, dp=2)
    info = get_model_info(state, am)
    assert info["runnable"]
    assert info["mem"].kv_reserved == pytest.approx(115.2e9 - 4e9 - 214_832_818_496 / 2)
    cur = placement_view(state, info)["cur"]
    assert cur["host_by_machine_gb"] == pytest.approx([63.36158248] * 4)
    assert (2, 1, 2) not in info["strats"]  # TP alone leaves all tables on one machine.
    # Qwen's table is on the first 13-layer stage, not the 14-layer final one.
    _, qwen = scenario(QWEN, "bf16", pp=3)
    mem = compute_memory(qwen.model, 1, 3, GPUS[SPARK], 0.9, 4, qwen.prec, EfficiencyParams())
    assert mem.kv_reserved == pytest.approx(
        115.2e9 - 4e9 - 70_968_356_856 * 13 / 40 - 40_960_917_504
    )


def test_discrete_host_checks_whole_resident_copies_even_at_batch_one():
    state, am = scenario(QWEN, "fp8", "TINYBOX_RED_FLASH", tp=2, dp=2)
    g, m = GPUS["TINYBOX_RED_FLASH"], am.model
    assert g.system_memory_gb == 32 and not g.unified_memory
    eff = EfficiencyParams()
    mem = compute_memory(m, 2, 1, g, 0.9, 4, "fp8", eff)
    assert mem.shared_host_charge == 0 and mem.kv_reserved == 28.8e9 - 4.48e9 - 38_763_966_458 / 2
    assert compute_memory(m, 2, 1, g, 0.9, 4, "fp8", eff, dp=2) is None
    assert (2, 1, 2) not in valid_strategies(m, 4, g, 0.9, 4, "fp8")
    assert compute_prefill(m, 2, 1, 1, 2, 128, g, 0.9, 4, "fp8", eff) is None
    assert "40.961 GB" in get_model_info(state, am)["issue"].detail
    # Move the second copy to a separate host, or provision sufficient RAM.
    for room in (replace(g, node_size=2), replace(g, system_memory_gb=64)):
        assert compute_memory(m, 2, 1, room, 0.9, 4, "fp8", eff, dp=2) == mem


def test_separate_assignments_cannot_both_claim_one_host_budget():
    state, first = scenario(QWEN, "fp8", "TINYBOX_RED_FLASH", tp=2)
    pool = state.gpus[0]
    pool.count = 6
    plan = plan_model_add(state, MODELS[QWEN])
    assert not plan or not plan.fits_now
    second = replace(first, uid=903)
    state.models.append(second)
    assert get_model_info(state, first)["runnable"]
    assert "Co-located host tables need 40.961 GB" in get_model_info(state, second)["issue"].detail
    assert len(resolve_deployment(state).decode) == 1
    assert pool_placement_view(state, pool)["machines"][0]["host_gb"] == pytest.approx(40.960917504)
    pool.gpus_per_machine = 2
    assert len(resolve_deployment(state).decode) == 2
    assert [
        row["host_gb"] for row in pool_placement_view(state, pool)["machines"]
    ] == pytest.approx([20.480458752, 20.480458752, 0])
