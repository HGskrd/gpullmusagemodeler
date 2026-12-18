"""Pack model copies into a pool and account for co-located host tables."""

from collections.abc import Iterator

from data import Model
from domain.assignments import GpuPool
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
