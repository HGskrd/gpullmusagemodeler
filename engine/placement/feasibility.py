"""Engine placement feasibility."""

from __future__ import annotations

from dataclasses import dataclass

from data import (
    EMBEDDING_DOC_BUCKETS,
    GPU,
    INPUT_BUCKETS,
    OUTPUT_BUCKETS,
    Model,
)
from data.use_case_modalities import model_workload_kind
from domain.configuration import PlannerState
from domain.distributions import avg_dist
from engine.inference.attention import context_supported
from engine.inference.decision import compute_decision
from engine.inference.decode import compute_decode
from engine.inference.embedding import compute_embedding_distribution, embedding_length_options
from engine.inference.overheads import effective_prefill_length
from engine.inference.prefill import compute_prefill
from engine.inference.results import PrefillResult
from engine.inference.speculation import SpecRuntime
from engine.inference.speech import compute_realtime_capacity


def probe_batch_sizes(dp: int) -> list[int]:
    values = {max(1, dp)}
    while max(values) < 128:
        values.add(max(values) * 2)
    return sorted(values)


Layout = tuple[int, int, int]


@dataclass(frozen=True)
class FitIssue:
    label: str
    detail: str
    context_limited: bool = False


def prefill_probe(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    layout: Layout,
    spec: SpecRuntime | None,
    batch: int = 1,
) -> PrefillResult | None:
    """A cache hit skips prompt work but the whole prompt must remain resident."""
    tp, pp, dp = layout
    prompt = avg_dist(state.in_dist, INPUT_BUCKETS)
    return compute_prefill(
        model,
        tp,
        pp,
        batch,
        dp,
        effective_prefill_length(prompt, state.prefix_hit_rate),
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        prec,
        state.prefill_efficiency,
        spec,
        kv_residency_seq_len=prompt,
    )


def _sample_performance(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    layout: Layout,
    batch: int,
    spec: SpecRuntime | None,
    phase: str,
) -> tuple[float, float] | None:
    """Probe the same workload as the model's chart, in its own units."""
    tp, pp, dp = layout
    if model.is_decision_model:
        decision = compute_decision(
            model,
            layout,
            batch,
            state.task_il,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.prefill_efficiency,
        )
        return (decision.input_tps, decision.rps) if decision else None
    if model.is_embedding_model:
        embedding = compute_embedding_distribution(
            model,
            layout,
            batch,
            state.embedding_doc_dist,
            EMBEDDING_DOC_BUCKETS,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.prefill_efficiency,
            **embedding_length_options(state),
        )
        return (embedding.tps, embedding.rps) if embedding else None
    if model.is_asr_model:
        speech = compute_realtime_capacity(
            model,
            layout,
            batch,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            prec,
            state.decode_efficiency,
        )
        if speech is None or speech.realtime_factor < 1:
            return None
        return (speech.total_tps, speech.realtime_factor)
    if phase == "prefill":
        prefill = prefill_probe(state, model, gpu, prec, layout, spec, batch)
        return (prefill.tps, prefill.rps) if prefill else None
    decode = compute_decode(
        model,
        tp,
        pp,
        batch,
        dp,
        gpu,
        state.mu,
        state.profiled_non_kv_gb,
        prec,
        state.in_dist,
        state.out_dist,
        state.decode_efficiency,
        spec,
    )
    return (decode.tps, -decode.lat) if decode else None


def workload_issue(
    state: PlannerState,
    model: Model,
    gpu: GPU,
    prec: str,
    layout: Layout,
    spec: SpecRuntime | None = None,
) -> FitIssue | None:
    """Explain a resident layout with no capacity at the current workload."""
    if model.text_only_artifact and any(
        p.workload_kind == "llm"
        and "images" in p.requires
        and (p.tokens_day > 0 or p.latent_jobs_day > 0)
        for p in state.projects
    ):
        return FitIssue(
            "needs vision",
            "This text-only pack omits the projector. Select a vision pack to serve image requests.",
        )
    if _sample_performance(state, model, gpu, prec, layout, 1, spec, "decode") is not None:
        if model_workload_kind(model) == "llm":
            prefill = prefill_probe(state, model, gpu, prec, layout, spec)
            if prefill is None or prefill.max_batch < 1:
                return FitIssue(
                    "prefill limit",
                    "Weights fit, but the full prompt and prefill workspace exceed the available memory. Shorten the prompt or free more memory.",
                )
        return None
    if model.decision_profile:
        length = state.task_il
        limit = model.decision_profile.max_sequence_length
    elif model.embedding_profile:
        length = max(
            (b.length for b, w in zip(EMBEDDING_DOC_BUCKETS, state.embedding_doc_dist) if w > 0),
            default=0,
        )
        limit = model.embedding_profile.input_limit(**embedding_length_options(state))
        if not model.embedding_profile.contextual_chunk_tokens:
            length = min(length, limit)
    elif model.realtime_profile:
        return FitIssue(
            "no streams",
            "The selected layout cannot sustain one audio stream. Check the work buffer and stream rate.",
        )
    else:
        prompt = avg_dist(state.in_dist, INPUT_BUCKETS)
        output = avg_dist(state.out_dist, OUTPUT_BUCKETS)
        for label, count, cap in (
            ("input", prompt, model.max_input_tokens),
            ("output", output, model.max_output_tokens),
        ):
            if cap and count > cap:
                return FitIssue(
                    "context limit",
                    f"The workload needs {count:,} {label} tokens. This model allows {cap:,}.",
                    context_limited=True,
                )
        length = prompt + output
        limit = model.max_context_tokens
        if spec and not spec.supports_context(length):
            return FitIssue(
                "draft context limit",
                f"The current workload needs {length:,} tokens. The selected draft allows {spec.profile.draft_max_context:,}. Shorten the request or disable drafting.",
                context_limited=True,
            )
        if context_supported(model, prompt, output):
            return FitIssue(
                "no KV slots",
                "Weights fit, but the KV cache cannot hold one average request. Shorten the workload or free more memory.",
            )
    if length > limit:
        return FitIssue(
            "context limit",
            f"The current workload needs {length:,} tokens. This model allows {limit:,}. Shorten the input or output.",
            context_limited=True,
        )
    return FitIssue(
        "work buffer",
        "Weights fit, but the work buffer cannot hold one request at the selected input length.",
    )
