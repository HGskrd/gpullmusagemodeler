"""Engine frontier."""

from data import GPU, Model
from domain.configuration import PlannerState
from engine.inference.decode import compute_decode


def _capacity(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    tp: int,
    pp: int,
    floor: float,
    minimum: int,
) -> tuple[int, float]:
    # Identical replicas can be filled independently. Probe one so a faster,
    # less loaded replica cannot hide a floor violation on another.
    def speed(users: int) -> tuple[float, int]:
        result = compute_decode(
            model,
            tp,
            pp,
            users,
            1,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.in_dist,
            state.out_dist,
            state.decode_efficiency,
        )
        return (result.per_user_tps, result.max_slots) if result else (0.0, 0)

    low = minimum
    rate, high = speed(low)
    if rate < floor:
        return 0, 0.0
    # With speculation off, decode step time is nondecreasing in batch size.
    while low < high:
        mid = (low + high + 1) // 2
        candidate, _ = speed(mid)
        if candidate >= floor:
            low, rate = mid, candidate
        else:
            high = mid - 1
    return low, rate
