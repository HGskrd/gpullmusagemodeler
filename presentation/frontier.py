"""Independent, full-pool alternatives for the hardware explorer."""

from calc import compute_decode, strategy_label, valid_strategies
from data import GPU, MODELS, Model
from data.arena import ARENA_TEXT
from data.artifacts import artifact_options, configured_model
from data.elo import AA_REFERENCE, estimate
from data.quantization_quality import quantization_loss
from state import GpuPool, PlannerState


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


def frontier_rows(pool: GpuPool, floor: float) -> list[dict]:
    state = PlannerState()
    gpu = pool.gpu
    rows = []
    for key, base in MODELS.items():
        if base.hidden or base.is_decision_model or base.is_asr_model or base.is_embedding_model:
            continue
        projected = estimate(key)
        aa_projected = estimate(key, aa=True)
        for option in artifact_options(base):
            best = 0
            model = configured_model(key, option["key"], "auto", "auto", "auto")
            prec = option["precision"]
            for tp, pp, dp in valid_strategies(
                model, pool.count, gpu, state.mu, state.profiled_non_kv_gb, prec
            ):
                users, rate = _capacity(state, model, gpu, prec, tp, pp, floor, best // dp + 1)
                if users:
                    best = users * dp
                    layout = strategy_label(tp, pp, dp)
                    speed = rate
            if best:
                variant, elo = ARENA_TEXT.get(key, ("", None))
                rows.append(
                    dict(
                        key=key,
                        name=base.name,
                        users=best,
                        speed=speed,
                        layout=layout,
                        artifact=option["label"],
                        artifact_id=option["key"],
                        precision=prec,
                        elo=elo,
                        elo_estimate=projected,
                        variant=variant,
                        aa=AA_REFERENCE.get(key),
                        aa_estimate=aa_projected,
                        loss=quantization_loss(base, option),
                    )
                )
    return rows
