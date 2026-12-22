"""Pack model copies into a pool and account for co-located host tables."""

from collections.abc import Iterator

from data import Model
from domain.assignments import GpuPool, ModelAssignment
from domain.configuration import PlannerState
from engine.inference.memory import host_bytes_by_stage


def pack_copy(free: list[int], tp: int, pp: int) -> Iterator[tuple[int, int, int]]:
    """Consume free slots, preferring intact copies and then intact TP groups."""

    def first_with_room(count: int) -> int | None:
        return next((i for i, slots in enumerate(free) if slots >= count), None)

    whole = first_with_room(tp * pp)
    for stage in range(pp):
        group = whole if whole is not None else first_with_room(tp)
        for rank in range(tp):
            mi = group if group is not None else first_with_room(1)
            if mi is None:
                return
            free[mi] -= 1
            yield mi, stage, rank


def pool_layout(am: ModelAssignment) -> tuple[int, int, int]:
    if am.model.is_embedding_model or am.model.is_decision_model:
        tp, pp, dp = am.prefill_tp, am.prefill_pp, am.prefill_dp
    else:
        tp, pp, dp = am.tp, am.pp, am.dp
    if min(tp, pp, dp) <= 0 or tp * pp * dp != am.gpu_count:
        return 1, 1, am.gpu_count
    return tp, pp, dp


def _fit_groups(capacities: list[int], sizes: list[int]) -> list[int] | None:
    """Place indivisible groups largest first. Bound retries on interactive requests."""
    if not sizes:
        return []
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    free = capacities.copy()
    result = [0] * len(sizes)
    if sizes[order[0]] > max(free):
        return None
    # Greedy for large sweeps. On smaller pools revisit earlier choices
    # when an irregular last machine makes first fit miss a valid packing.
    if len(order) > 128:
        for i in order:
            machine = next((j for j, n in enumerate(free) if n >= sizes[i]), None)
            if machine is None:
                return None
            free[machine] -= sizes[i]
            result[i] = machine
        return result

    budget = 4096

    def place(index: int) -> bool:
        nonlocal budget
        if index == len(order):
            return True
        i = order[index]
        seen: set[int] = set()
        for j, n in enumerate(free):
            if budget <= 0:
                return False
            if n < sizes[i] or n in seen:
                continue
            seen.add(n)
            budget -= 1
            free[j] -= sizes[i]
            result[i] = j
            if place(index + 1):
                return True
            free[j] += sizes[i]
        return False

    return result if place(0) else None


def pack_pool(capacities: list[int], models: list[ModelAssignment]) -> list[list[int]]:
    """Machine per GPU in assignment, replica, stage and rank order."""
    free = capacities.copy()
    original = []
    movable = []
    available = capacities.copy()
    for i, am in enumerate(models):
        tp, pp, dp = pool_layout(am)
        slots = [mi for _ in range(dp) for mi, _, _ in pack_copy(free, tp, pp)]
        original.append(slots)
        if am.model.host_weight_bytes(am.prec):
            # Preserve the rank-zero host RAM reservations used by host_overflow.
            for mi in slots:
                available[mi] -= 1
        else:
            movable.append((i, tp, pp, dp))
    if len(capacities) < 2 or any(len(row) != am.gpu_count for row, am in zip(original, models)):
        return original

    # Keep a whole deployment together where possible. Independent replicas
    # may move next, then pipeline stages, before splitting a tensor group.
    node_size = max(capacities)
    for level in range(3):
        groups: list[tuple[int, int, int]] = []
        for i, tp, pp, dp in movable:
            # A group wider than a node should not prevent the rest of the
            # pool from being packed. Split only at valid layout boundaries.
            widths = (tp * pp * dp, tp * pp, tp)
            width = next((w for w in widths[level:] if w <= node_size), tp)
            for offset in range(0, tp * pp * dp, width):
                for rank in range(0, width, node_size):
                    groups.append((i, offset + rank, min(node_size, width - rank)))
        if all(len(set(original[i][start : start + width])) == 1 for i, start, width in groups):
            return original
        machines = _fit_groups(available, [width for _, _, width in groups])
        if machines is not None:
            for (i, start, width), mi in zip(groups, machines, strict=True):
                original[i][start : start + width] = [mi] * width
            return original
    return original


def host_overflow(
    state: PlannerState,
    pool: GpuPool,
    model: Model,
    prec: str,
    layout: tuple[int, int, int],
    uid: int | None = None,
) -> float:
    """Return peak host demand in bytes if adding this assignment exceeds RAM.

    Follow the allocation map's first-fit order. Earlier resident assignments
    keep their allocations. A new candidate has no UID and goes last.
    """
    gpu = pool.gpu
    if gpu.system_memory_gb is None or gpu.unified_memory or not model.host_weight_bytes(prec):
        return 0.0
    limit = gpu.system_memory_gb * 1e9
    earlier = []
    total = model.host_weight_bytes(prec) * layout[2]
    for other in state.models:
        if other.uid == uid:
            break
        if other.gpu_uid != pool.uid or not other.gpu_count:
            continue
        earlier.append(other)
        total += other.model.host_weight_bytes(other.prec) * other.dp
    # Avoid packing a large pool when even placing all tables on one
    # machine would be safe. Layout memory already checked each copy.
    tp, pp, dp = layout
    if total <= limit or (not earlier and (dp == 1 or gpu.node_size % (tp * pp) == 0)):
        return 0.0
    full, rem = divmod(pool.count, gpu.node_size)
    free = [gpu.node_size] * full + ([rem] if rem else [])
    hosts = [0.0] * len(free)

    def allocate(m: Model, p: str, tp: int, pp: int, dp: int) -> float:
        stages = host_bytes_by_stage(m, p, pp)
        peak = 0.0
        for _ in range(dp):
            for mi, stage, rank in pack_copy(free, tp, pp):
                if rank == 0 and stages[stage]:
                    hosts[mi] += stages[stage]
                    peak = max(peak, hosts[mi])
        return peak

    for other in earlier:
        tp, pp, dp = other.tp, other.pp, other.dp
        if tp * pp * dp != other.gpu_count:
            tp, pp, dp = 1, 1, other.gpu_count
        allocate(other.model, other.prec, tp, pp, dp)
    peak = allocate(model, prec, *layout)
    return peak if peak > limit else 0.0
