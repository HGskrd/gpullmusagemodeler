"""Presentation frontier."""

from data import MODELS
from data.arena import ARENA_TEXT
from data.artifacts import artifact_options, configured_model
from data.elo import AA_REFERENCE, estimate
from data.quantization_quality import quantization_loss
from domain.assignments import GpuPool
from domain.configuration import PlannerState
from engine.frontier import _capacity
from engine.inference.parallelism import strategy_label
from engine.inference.strategies import valid_strategies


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
