"""Engine inference communication."""

from __future__ import annotations

from data import (
    GPU,
    Model,
)
from domain.efficiency import EfficiencyParams
from engine.inference.constants import LONG_CTX_DCP_SEQ
from engine.inference.parallelism import kv_duplication_groups
from engine.inference.results import CommBreakdown


def _eff_collective_bw(tp: int, g: GPU) -> float:
    if tp <= g.node_size:
        return g.scale_up_collective_bw
    return g.inter_node_bw


def physical_placement(tp: int, pp: int, dp: int, node_size: int) -> list[list[dict]]:
    """Pack intact TP groups; keep each replica's stage boundaries identical.

    A replica that fits on one node can share it with other complete replicas.
    Larger replicas start on a fresh node. Unused slots are explicit.
    """
    node_size = max(1, node_size)
    machines: list[list[dict]] = [[]]
    for rep in range(dp):
        if machines[-1] and (tp * pp > node_size or len(machines[-1]) + tp * pp > node_size):
            machines.append([])
        for stage in range(pp):
            if machines[-1] and (tp > node_size or len(machines[-1]) + tp > node_size):
                machines.append([])
            for rank in range(tp):
                if len(machines[-1]) == node_size:
                    machines.append([])
                machines[-1].append({"rep": rep, "stage": stage, "rank": rank})
    for machine in machines:
        machine.extend(
            {"rep": None, "stage": None, "rank": None} for _ in range(node_size - len(machine))
        )
    return machines


def pp_boundary_counts(tp: int, pp: int, g: GPU) -> tuple[int, int]:
    if pp <= 1:
        return 0, 0
    if tp > g.node_size:
        return 0, pp - 1
    stages = {}
    for index, machine in enumerate(physical_placement(tp, pp, 1, g.node_size)):
        for slot in machine:
            if slot["stage"] is not None:
                stages[slot["stage"]] = index
    intra = sum(stages[i] == stages[i - 1] for i in range(1, pp))
    return intra, pp - 1 - intra


def link_cost(g: GPU, cross_node: bool, eff: EfficiencyParams) -> tuple[float, float, float]:
    """Usable bandwidth fraction, startup seconds and hidden TP fraction.

    Uncalibrated tiers use the catalog's one-way BW as a proxy for local
    fabric quality. A cross-node group pays for the slower network path.
    """
    if not eff.link_eff:
        return eff.bw_eff, 3e-6, eff.ar_overlap
    if cross_node:
        return eff.link_eff, 12e-6, eff.ar_overlap * 0.25
    if g.scale_up_collective_bw <= 64e9:
        return eff.link_eff, 6e-6, eff.ar_overlap * 0.5
    return eff.link_eff, 3e-6, eff.ar_overlap


def hybrid_tp_seconds(
    m: Model,
    g: GPU,
    tp: int,
    tokens: float,
    bw_eff: float,
    ar_overlap: float,
    *,
    draft: bool = False,
    shortcut_overlap: float = 0.0,
    startup: float = 3e-6,
) -> float:
    if tp <= 1:
        return 0.0
    assert m.hybrid_moe

    def reduction(width: int) -> float:
        payload = tokens * width * 2
        return startup + payload * 2 * (tp - 1) / (tp * _eff_collective_bw(tp, g) * bw_eff)

    dense = 2 if draft else m.layers
    routed = 1 if draft else m.hybrid_moe.routed_layers * (1 - shortcut_overlap)
    return (dense * reduction(m.hidden_size) + routed * reduction(m.moe_latent_dim)) * (
        1 - ar_overlap
    )


def _dense_tp_oh(
    tp: int,
    pp: int,
    batch_tokens: float,
    m: Model,
    g: GPU,
    bw_eff: float,
    overlap: float,
    shortcut_overlap: float = 0.0,
    startup: float = 3e-6,
) -> float:
    if tp <= 1:
        return 0.0
    collective_bw = _eff_collective_bw(tp, g) * bw_eff
    msg = batch_tokens * m.hidden_size * 2
    if m.hybrid_moe:
        # One reduction per mixer and dense/shared FFN. Every routed path
        # also reduces its latent result before the replicated up projection.
        return (
            hybrid_tp_seconds(
                m,
                g,
                tp,
                batch_tokens,
                bw_eff,
                overlap,
                shortcut_overlap=shortcut_overlap,
                startup=startup,
            )
            / pp
        )
    stage_layers = m.layers / pp
    # A standard tensor-parallel transformer block has one row-parallel reduction
    # after attention and one after the MLP. The ring factor below is per collective.
    collectives_per_layer = 2
    comm_time = stage_layers * collectives_per_layer * (msg * 2 * (tp - 1) / (tp * collective_bw))
    latency = stage_layers * collectives_per_layer * startup
    return (comm_time + latency) * (1 - overlap)


def _pp_boundary_oh(
    tp: int, pp: int, batch_tokens: float, m: Model, g: GPU, eff: EfficiencyParams
) -> tuple[float, int]:
    intra, cross = pp_boundary_counts(tp, pp, g)
    if intra + cross <= 0:
        return 0.0, 0
    msg = batch_tokens * m.hidden_size * 2
    if m.hybrid_moe:
        msg *= m.hybrid_moe.residual_streams
    bw_eff, local_start, _ = link_cost(g, False, eff)
    _, remote_start, _ = link_cost(g, True, eff)
    intra_time = intra * (msg / (g.scale_up_collective_bw * bw_eff)) if intra else 0.0
    cross_time = cross * (msg / (g.inter_node_bw * bw_eff)) if cross else 0.0
    latency = intra * local_start + cross * remote_start
    return intra_time + cross_time + latency, cross


def communication_breakdown(
    m: Model,
    tp: int,
    pp: int,
    batch_tokens: float,
    avg_seq: float,
    g: GPU,
    eff: EfficiencyParams,
) -> CommBreakdown:
    pp_boundary, pp_cross = _pp_boundary_oh(tp, pp, batch_tokens, m, g, eff)
    bandwidth, startup, overlap = link_cost(g, tp > g.node_size, eff)
    return CommBreakdown(
        dense_tp=_dense_tp_oh(
            tp, pp, batch_tokens, m, g, bandwidth, overlap, eff.shortcut_overlap, startup
        ),
        pp_boundary=pp_boundary,
        tp_cross_node=tp > g.node_size,
        pp_cross_node_boundaries=pp_cross,
        ep_advisory=m.is_moe and (tp * pp > g.node_size),
        expert_parallel_unmodeled=m.is_moe,
        dcp_advisory=(
            getattr(m, "embedding_profile", None) is None
            and avg_seq >= LONG_CTX_DCP_SEQ
            and (tp > 1 or kv_duplication_groups(m, tp) > 1)
        ),
    )
