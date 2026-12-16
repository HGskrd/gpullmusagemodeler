"""Machine placement view: how a model's TP/PP/DP layout lands on machines.

Mirrors the planner's own assumptions, it does not add new physics:
- TP groups are kept intact when they fit within a machine, leaving explicit empty slots;
- GPUs are filled copy by copy, stage by stage, TP rank by TP rank;
- inside a machine collectives use ``GPU.scale_up_collective_bw``; between
  machines ``GPU.inter_node_bw`` (pool override, default 200 Gb/s per GPU);
- MoE expert dispatch/combine traffic is not modelled anywhere.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from data import GPU
from domain.assignments import GpuPool, ModelAssignment, pool_gpu
from domain.configuration import PlannerState
from engine.inference.communication import (
    communication_breakdown,
    physical_placement,
    pp_boundary_counts,
)
from engine.inference.decode import compute_decode
from engine.inference.memory import compute_memory
from engine.inference.runtime import spec_runtime_for
from engine.placement.feasibility import probe_batch_sizes
from engine.placement.resolution import evaluate_deployment
from engine.placement.strategies import preferred_strategy
from presentation.formatting import layout_label, short_model_name

COPY_COLORS = [
    "#3266ad",
    "#1D9E75",
    "#BA7517",
    "#7F77DD",
    "#D85A30",
    "#A32D2D",
    "#5F8A8B",
    "#8C6D46",
]


def _scale_up_label(g: GPU) -> str:
    # Catalog has no interconnect name; PCIe-class peer bandwidth is <= 128 GB/s bidir.
    return "PCIe" if g.scale_up_p2p_bw_bidir <= 128e9 else "NVLink"


def _machines(tp: int, pp: int, dp: int, node_size: int, gpu_count: int) -> list[list[dict]]:
    return physical_placement(tp, pp, dp, node_size)


def _layout_row(
    state: PlannerState, am: ModelAssignment, g: GPU, tp: int, pp: int, dp: int
) -> dict:
    m = am.model
    spec = spec_runtime_for(state, am, m)
    machines = _machines(tp, pp, dp, g.node_size, am.gpu_count)
    copy_machines: dict[int, set[int]] = {}
    first_stage_machine: dict[int, int] = {}
    for mi, machine in enumerate(machines):
        for slot in machine:
            if slot["rep"] is None:
                continue
            copy_machines.setdefault(slot["rep"], set()).add(mi)
            if slot["stage"] == 0 and slot["rank"] == 0:
                first_stage_machine[slot["rep"]] = mi
    span = max((len(v) for v in copy_machines.values()), default=1)
    # Machines that share a split copy with each machine (network actually used).
    partner_sets: list[set[int]] = [set() for _ in machines]
    for ms in copy_machines.values():
        for mi in ms:
            partner_sets[mi] |= ms - {mi}
    partners = [", ".join(f"M{p + 1}" for p in sorted(ps)) for ps in partner_sets]
    _, pp_cross = pp_boundary_counts(tp, pp, g)
    tp_cross = tp > g.node_size
    host_per_copy = m.host_weight_bytes(am.prec)
    host_by_machine = [0.0] * len(machines)
    for mi in first_stage_machine.values():
        host_by_machine[mi] += host_per_copy

    mem = compute_memory(
        m, tp, pp, g, state.mu, state.profiled_non_kv_gb, am.prec, state.decode_efficiency, spec
    )
    peak_tps, peak_bs, step_ms = 0, 0, 0.0
    for bs in probe_batch_sizes(dp):
        r = compute_decode(
            m,
            tp,
            pp,
            bs,
            dp,
            g,
            state.mu,
            state.profiled_non_kv_gb,
            am.prec,
            state.in_dist,
            state.out_dist,
            state.decode_efficiency,
            spec,
        )
        if r and r.tps > peak_tps:
            peak_tps, peak_bs, step_ms = r.tps, bs, r.step_ms
    light = compute_decode(
        m,
        tp,
        pp,
        dp,
        dp,
        g,
        state.mu,
        state.profiled_non_kv_gb,
        am.prec,
        state.in_dist,
        state.out_dist,
        state.decode_efficiency,
        spec,
    )
    per_user = (light.tps / dp) if light else 0.0
    max_slots = light.max_slots if light else 0
    batch_tokens = max(1, min(32, math.ceil(32 / max(dp, 1))))
    comm = communication_breakdown(m, tp, pp, batch_tokens, 2000, g, state.decode_efficiency)
    comm_ms = (comm.dense_tp + comm.pp_boundary) * 1e3
    return {
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "label": layout_label(tp, pp, dp),
        "copy_gpus": tp * pp,
        "machines": machines,
        "span": span,
        "partners": partners,
        "copies_per_machine": (g.node_size // (tp * pp)) if tp * pp <= g.node_size else 0,
        "tp_cross": tp_cross,
        "pp_cross": pp_cross,
        "net_hops": pp_cross + (1 if tp_cross else 0),
        "ep_cross": bool(m.is_moe and span > 1),
        "kv_gb": (mem.kv_budget / 1e9) if mem else 0.0,
        "max_slots": max_slots,
        "peak_tps": peak_tps,
        "peak_bs": peak_bs,
        "step_ms": step_ms,
        "per_user": per_user,
        "comm_ms": comm_ms,
        "host_by_machine_gb": [b / 1e9 for b in host_by_machine],
        "host_max_gb": max(host_by_machine) / 1e9 if host_by_machine else 0.0,
    }


def pool_placement_view(state: PlannerState, gp: GpuPool) -> Optional[dict]:
    """Unified machine allocation map for one GPU pool across all deployed models.

    Packs every deployed model's copies onto the pool's machines in order,
    keeping each copy (and each TP group) inside one machine whenever room
    exists, and leaving remaining pool GPUs visibly free.
    """
    if gp.count <= 0:
        return None
    g = gp.gpu
    node_size = max(1, g.node_size)
    full, rem = divmod(gp.count, node_size)
    capacities = [node_size] * full + ([rem] if rem else [])
    n_machines = len(capacities)
    slots_by_machine: list[list[Optional[dict]]] = [[None] * cap for cap in capacities]
    free_idx = [0] * n_machines
    partner_sets: list[set[int]] = [set() for _ in range(n_machines)]
    models_summary: list[dict] = []
    any_span = False
    any_ep_cross = False

    def _assign_slot(mi: int, slot_data: dict) -> None:
        pos = free_idx[mi]
        prev = slots_by_machine[mi][pos - 1] if pos > 0 else None
        slot_data["copy_start"] = bool(
            prev is not None and prev["uid"] == slot_data["uid"] and prev["rep"] != slot_data["rep"]
        )
        slots_by_machine[mi][pos] = slot_data
        free_idx[mi] += 1

    active_models = [am for am in state.models if am.gpu_uid == gp.uid and am.gpu_count > 0]
    for am in active_models:
        m = am.model
        if m.is_embedding_model or m.is_decision_model:
            tp, pp, dp = am.prefill_tp, am.prefill_pp, am.prefill_dp
        else:
            tp, pp, dp = am.tp, am.pp, am.dp
        if tp <= 0 or pp <= 0 or dp <= 0 or tp * pp * dp != am.gpu_count:
            tp, pp, dp = 1, 1, am.gpu_count

        evaluation = evaluate_deployment(state, am, g)
        mem = (
            evaluation.prefill_memory
            if m.is_embedding_model or m.is_decision_model
            else evaluation.decode_memory
        )
        kv_gb = (mem.kv_budget / 1e9) if mem else 0.0
        copy_size = tp * pp
        sname = short_model_name(m.name)
        layout_str = layout_label(tp, pp, dp)
        model_max_span = 1

        for rep in range(dp):
            copy_machines: set[int] = set()
            whole_mi = next(
                (i for i in range(n_machines) if capacities[i] - free_idx[i] >= copy_size),
                None,
            )
            if whole_mi is not None:
                for stage in range(pp):
                    for rank in range(tp):
                        _assign_slot(
                            whole_mi,
                            {
                                "uid": am.uid,
                                "model_key": am.model_key,
                                "name": m.name,
                                "short_name": sname,
                                "color": m.color,
                                "rep": rep,
                                "dp": dp,
                                "stage": stage,
                                "pp": pp,
                                "rank": rank,
                                "tp": tp,
                                "layout": layout_str,
                                "kv_gb": kv_gb,
                            },
                        )
                copy_machines.add(whole_mi)
            else:
                for stage in range(pp):
                    tp_mi = next(
                        (i for i in range(n_machines) if capacities[i] - free_idx[i] >= tp),
                        None,
                    )
                    if tp_mi is not None:
                        for rank in range(tp):
                            _assign_slot(
                                tp_mi,
                                {
                                    "uid": am.uid,
                                    "model_key": am.model_key,
                                    "name": m.name,
                                    "short_name": sname,
                                    "color": m.color,
                                    "rep": rep,
                                    "dp": dp,
                                    "stage": stage,
                                    "pp": pp,
                                    "rank": rank,
                                    "tp": tp,
                                    "layout": layout_str,
                                    "kv_gb": kv_gb,
                                },
                            )
                        copy_machines.add(tp_mi)
                    else:
                        for rank in range(tp):
                            any_mi = next(
                                (i for i in range(n_machines) if free_idx[i] < capacities[i]),
                                None,
                            )
                            if any_mi is None:
                                break
                            _assign_slot(
                                any_mi,
                                {
                                    "uid": am.uid,
                                    "model_key": am.model_key,
                                    "name": m.name,
                                    "short_name": sname,
                                    "color": m.color,
                                    "rep": rep,
                                    "dp": dp,
                                    "stage": stage,
                                    "pp": pp,
                                    "rank": rank,
                                    "tp": tp,
                                    "layout": layout_str,
                                    "kv_gb": kv_gb,
                                },
                            )
                            copy_machines.add(any_mi)

            if len(copy_machines) > 1:
                any_span = True
                if m.is_moe:
                    any_ep_cross = True
                model_max_span = max(model_max_span, len(copy_machines))
                for mi in copy_machines:
                    partner_sets[mi] |= copy_machines - {mi}

        models_summary.append(
            {
                "name": sname,
                "full_name": m.name,
                "color": m.color,
                "layout": layout_str,
                "gpu_count": am.gpu_count,
                "span": model_max_span,
            }
        )

    raw_machines: list[dict[str, Any]] = []
    # Track which cross-machine link type connects consecutive machines (mi -> mi+1).
    link_kinds: list[Optional[dict[str, str]]] = [None] * max(0, n_machines - 1)
    # Detect whether any spanning copy uses TP across machines vs PP across machines.
    copy_machine_span: dict[tuple[int, int], set[int]] = {}
    copy_tp_cross: dict[tuple[int, int], bool] = {}
    copy_label: dict[tuple[int, int], str] = {}
    for mi, slots in enumerate(slots_by_machine):
        for s in slots:
            if s is None:
                continue
            ck = (s["uid"], s["rep"])
            copy_machine_span.setdefault(ck, set()).add(mi)
            copy_label[ck] = s["layout"]
            if s["tp"] > node_size:
                copy_tp_cross[ck] = True
    for ck, mset in copy_machine_span.items():
        if len(mset) <= 1:
            continue
        sorted_m = sorted(mset)
        is_tp = copy_tp_cross.get(ck, False)
        # Also detect TP split caused by fragmentation (same stage across multiple machines).
        if not is_tp:
            stage_machines: dict[int, set[int]] = {}
            for mi in sorted_m:
                for s in slots_by_machine[mi]:
                    if s is not None and (s["uid"], s["rep"]) == ck:
                        stage_machines.setdefault(s["stage"], set()).add(mi)
            if any(len(sm) > 1 for sm in stage_machines.values()):
                is_tp = True
        kind = "tp" if is_tp else "pp"
        lbl = f"⇄ {copy_label[ck]}" if is_tp else "PP →"
        for a, b in zip(sorted_m, sorted_m[1:], strict=False):
            for idx in range(a, b):
                cur_link = link_kinds[idx]
                # TP (red) takes precedence over PP (amber) if both cross the same wire.
                if cur_link is None or (cur_link["kind"] == "pp" and kind == "tp"):
                    link_kinds[idx] = {"kind": kind, "label": lbl}

    for mi, slots in enumerate(slots_by_machine):
        partners = ", ".join(f"M{p + 1}" for p in sorted(partner_sets[mi]))
        used = sum(1 for s in slots if s is not None)
        # Group contiguous slots belonging to the same (model copy, stage) or free run.
        groups: list[dict[str, Any]] = []
        for s in slots:
            if s is None:
                if groups and groups[-1]["is_free"]:
                    groups[-1]["count"] += 1
                    groups[-1]["slots"].append(None)
                else:
                    groups.append(
                        {
                            "is_free": True,
                            "count": 1,
                            "color": None,
                            "tag": "",
                            "name": "Free",
                            "slots": [None],
                        }
                    )
            else:
                gkey = (s["uid"], s["rep"], s["stage"])
                if groups and not groups[-1]["is_free"] and groups[-1]["gkey"] == gkey:
                    groups[-1]["count"] += 1
                    groups[-1]["slots"].append(s)
                else:
                    if s["pp"] > 1 and s["tp"] > 1:
                        tag = f"S{s['stage'] + 1}·TP{s['tp']}"
                    elif s["pp"] > 1:
                        tag = f"S{s['stage'] + 1}"
                    elif s["tp"] > 1:
                        tag = f"TP{s['tp']}"
                    elif s["dp"] > 1:
                        tag = f"#{s['rep'] + 1}"
                    else:
                        tag = ""
                    groups.append(
                        {
                            "is_free": False,
                            "gkey": gkey,
                            "count": 1,
                            "color": s["color"],
                            "tag": tag,
                            "name": s["short_name"],
                            "full_name": s["name"],
                            "layout": s["layout"],
                            "slots": [s],
                        }
                    )
        mach_hot_kind: Optional[str] = None
        if partners:
            adj_kinds = [
                lnk["kind"]
                for idx in (mi - 1, mi)
                if 0 <= idx < len(link_kinds)
                for lnk in (link_kinds[idx],)
                if lnk is not None
            ]
            mach_hot_kind = "tp" if "tp" in adj_kinds else ("pp" if "pp" in adj_kinds else "tp")
        raw_machines.append(
            {
                "index": mi,
                "short_id": f"M{mi + 1}",
                "label": f"Machine {mi + 1}",
                "slots": slots,
                "groups": groups,
                "cols": min(len(slots), 8),
                "used": used,
                "total": len(slots),
                "partners": partners,
                "hot_kind": mach_hot_kind,
                "link_next": link_kinds[mi] if mi < len(link_kinds) else None,
                "repeat": 1,
            }
        )

    # Collapse consecutive identical machines for very large clusters (>8 machines).
    if len(raw_machines) > 8:
        collapsed: list[dict] = []

        def _sig(mach: dict) -> tuple:
            return (
                mach["partners"],
                mach["hot_kind"],
                tuple(
                    (s["uid"], s["rep"], s["stage"], s["rank"]) if s is not None else None
                    for s in mach["slots"]
                ),
            )

        for mach in raw_machines:
            if collapsed and _sig(collapsed[-1]) == _sig(mach):
                prev = collapsed[-1]
                prev["repeat"] += 1
                start_i = prev["index"] + 1
                end_i = mach["index"] + 1
                prev["short_id"] = f"M{start_i}–{end_i}"
                prev["label"] = f"Machines {start_i}–{end_i}"
                prev["link_next"] = mach["link_next"]
            else:
                collapsed.append(mach)
        display_machines = collapsed
    else:
        display_machines = raw_machines

    total_used = sum(free_idx)
    return {
        "machines": display_machines,
        "n_machines": n_machines,
        "node_size": node_size,
        "total_gpus": gp.count,
        "used_gpus": total_used,
        "free_gpus": gp.count - total_used,
        "scale_up_label": _scale_up_label(g),
        "scale_up_gbs": g.scale_up_collective_bw / 1e9,
        "bus_heavy": g.scale_up_p2p_bw_bidir > 128e9,
        "network_gbs": g.inter_node_bw / 1e9,
        "network_gbps": g.inter_node_bw * 8 / 1e9,
        "any_span": any_span,
        "any_ep_cross": any_ep_cross,
        "models": models_summary,
    }


def placement_view(state: PlannerState, info: dict) -> Optional[dict]:
    am: ModelAssignment = info["am"]
    g: Optional[GPU] = info.get("gpu")
    if g is None or am.gpu_count <= 0 or not info.get("strats"):
        return None
    cur = _layout_row(state, am, g, am.tp, am.pp, am.dp)
    return {
        "cur": cur,
        "node_size": g.node_size,
        "n_machines": len(cur["machines"]),
        "scale_up_label": _scale_up_label(g),
        "scale_up_gbs": g.scale_up_collective_bw / 1e9,
        "network_gbs": g.inter_node_bw / 1e9,
        "network_gbps": g.inter_node_bw * 8 / 1e9,
        "host_per_copy_gb": am.model.host_weight_bytes(am.prec) / 1e9,
        "colors": COPY_COLORS,
    }


NETWORK_GBPS = (100.0, 200.0, 400.0, 800.0)
SHAPE_SIZES = (1, 2, 4, 6, 8, 16)


def _machine_shape_label(count: int, size: int) -> str:
    full, remainder = divmod(count, size)
    if not full:
        return f"1 × {remainder} GPU ({size} slots)"
    if remainder:
        return f"{full} × {size} + 1 × {remainder} GPU"
    return f"{full} × {size} GPU"


def _best_on(state: PlannerState, am: ModelAssignment, g: GPU) -> Optional[dict]:
    if am.gpu_count <= 0:
        return None
    tp, pp, dp = preferred_strategy(state, am, g, "decode")
    row = _layout_row(state, am, g, tp, pp, dp)
    return row if row["peak_tps"] > 0 else None


def machine_controls(state: PlannerState, gp: GpuPool) -> dict:
    """Cheap control metadata; shape comparisons are calculated only on demand."""
    base = pool_gpu(gp.gpu_type)
    cur = gp.gpu
    default_size = gp.default_machine_size
    sizes = sorted({s for s in SHAPE_SIZES if s <= gp.count} | {default_size, cur.node_size})
    return {
        "sizes": sizes,
        "shape_labels": {size: _machine_shape_label(gp.count, size) for size in sizes},
        "networks": sorted(set(NETWORK_GBPS) | {cur.inter_node_bw * 8 / 1e9}),
        "default_size": default_size,
        "default_net": base.inter_node_bw * 8 / 1e9,
        "cur_size": cur.node_size,
        "cur_net": cur.inter_node_bw * 8 / 1e9,
        "has_models": any(
            am.gpu_uid == gp.uid
            and am.gpu_count > 0
            and not (
                am.model.is_embedding_model or am.model.is_asr_model or am.model.is_decision_model
            )
            for am in state.models
        ),
    }


def machine_options(state: PlannerState, gp: GpuPool) -> dict:
    """Machine shapes for one pool and what each does to its deployed models.

    Each cell re-runs the planner's own layout pick (decode, <=128 users) on the
    candidate shape; the current cell also carries the deployed layout's own
    throughput, and every delta is relative to that. Expert dispatch/combine
    traffic is still not modelled.
    """
    base = pool_gpu(gp.gpu_type)
    cur = gp.gpu
    controls = machine_controls(state, gp)
    sizes = controls["sizes"]
    networks = controls["networks"]
    models = [am for am in state.models if am.gpu_uid == gp.uid and am.gpu_count > 0]
    llms = [
        am
        for am in models
        if not (am.model.is_embedding_model or am.model.is_asr_model or am.model.is_decision_model)
    ]
    grid: list[dict] = []
    best = None
    current_cell = None
    for size in sizes:
        machines = max(1, math.ceil(gp.count / size))
        cells = []
        for net in networks:
            g = pool_gpu(gp.gpu_type, size, net)
            rows = [_best_on(state, am, g) for am in llms]
            ok = [r for r in rows if r]
            tps = sum(r["peak_tps"] for r in ok)
            cell = {
                "size": size,
                "net": net,
                "machines": machines,
                "tps": tps,
                "per_user": min((r["per_user"] for r in ok), default=0.0),
                "span": max((r["span"] for r in ok), default=1),
                "layouts": " + ".join(r["label"] for r in ok),
                "host_max_gb": max((r["host_max_gb"] for r in ok), default=0.0),
                "is_current": size == cur.node_size and abs(net * 1e9 / 8 - cur.inter_node_bw) < 1,
                "is_default": size == controls["default_size"]
                and abs(net * 1e9 / 8 - base.inter_node_bw) < 1,
            }
            if cell["is_current"]:
                # The deployment as configured now, which may be a layout the
                # user chose rather than the planner's pick for this shape.
                own = [_layout_row(state, am, g, am.tp, am.pp, am.dp) for am in llms]
                own_ok = [r for r in own if r["peak_tps"] > 0]
                cell["own_tps"] = sum(r["peak_tps"] for r in own_ok)
                cell["own_layouts"] = " + ".join(r["label"] for r in own_ok)
                cell["own_is_pick"] = cell["own_layouts"] == cell["layouts"]
                current_cell = cell
            cells.append(cell)
        grid.append({"size": size, "cells": cells})
    cells_all = [c for row in grid for c in row["cells"] if c["tps"] > 0]
    if cells_all:
        top = max(c["tps"] for c in cells_all)
        # Within 0.5% is a tie: keep the current shape, then the fewest network
        # crossings, then the pool's default, then fewer, larger machines.
        near = [c for c in cells_all if c["tps"] >= top * 0.995]
        best = min(
            near,
            key=lambda c: (
                not c["is_current"],
                c["span"],
                not c["is_default"],
                c["machines"],
                c["net"],
            ),
        )
    for row in grid:
        for cell in row["cells"]:
            cell["is_best"] = cell is best
            # Gains are measured against what is deployed now (own_tps).
            base_tps = current_cell.get("own_tps", 0.0) if current_cell else 0.0
            cell["delta"] = (cell["tps"] / base_tps - 1) if base_tps else 0.0
    return {
        **controls,
        "grid": grid,
        "best": best,
        "current": current_cell,
        "n_llms": len(llms),
    }
