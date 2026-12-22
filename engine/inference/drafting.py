"""One non-hybrid draft pass. Mistral GDP has a separate tensor-level model."""

from __future__ import annotations

from data import GPU, Model
from domain.efficiency import EfficiencyParams
from engine.inference.attention import _causal_attention_pairs, _decode_attention_work
from engine.inference.geometry import (
    per_replica_recurrent_state_bytes,
    per_replica_token_kv_cache_bytes,
    per_replica_token_kv_read_bytes,
)
from engine.inference.memory import draft_cache_bytes, draft_flops, draft_state_bytes
from engine.inference.speculation import SpecRuntime


def draft_pass_seconds(
    m: Model,
    g: GPU,
    prec: str,
    tp: int,
    pp: int,
    eff: EfficiencyParams,
    spec: SpecRuntime,
    batch: int,
    context: float,
    positions: int,
    *,
    prefill: bool = False,
) -> float:
    """Sequential time across all draft stages, before collective/launch costs.

    The caller has already split decode into pipeline microbatches. Sum one
    traversal of the drafter on a tensor rank, without duplicating a shallow
    draft module on each of the target's PP stages. Prompt positions are fresh
    queries only. Context includes any cached prefix.
    """
    p = spec.profile
    if p.method == "ngram" or positions <= 0 or batch <= 0:
        return 0.0
    if prefill and p.shares_target_kv:
        # Assistant cross-attends to the target cache. Only the last prompt
        # position starts drafting, with no second prompt cache to populate.
        positions = 1
    tokens = batch * positions
    weights = spec.weight_reads(m, tokens, prefill=prefill, reuse=eff.expert_reuse) / tp
    projection_only = prefill and p.draft_tensors is not None
    if prefill and p.draft_tensors:
        # Project target features and seed every draft layer's KV. The prompt
        # does not execute the parallel proposal network or its logits head.
        linear = 2.0 * p.draft_tensors.prefill_params * tokens
    else:
        # A standalone tied head needs logits for the last prompt position
        # per request. Other unprofiled neural drafters (including native MTP)
        # use a conservative full forward to initialize their own caches.
        linear = 2 * spec.draft_active_params * tokens
        if prefill:
            linear -= 2 * p.draft_output_params * (tokens - batch)
            linear -= 2 * p.shared_output_params * tokens

    prefix = max(context - positions, 0)
    history = prefix if prefill else context
    if p.draft_kv_heads:
        state = draft_state_bytes(spec, 1, tp)
        row = draft_cache_bytes(spec, 1, 1, tp, 0) - state
        reads = draft_cache_bytes(spec, history, 1, tp, 0, read=True) - state
    else:
        # For profiles without a draft config the catalog's fraction of the
        # target is a capacity/traffic proxy, not a measured tensor layout.
        state = p.kv_overhead * per_replica_recurrent_state_bytes(m, prec, 1, tp)
        row = p.kv_overhead * per_replica_token_kv_cache_bytes(m, 1, prec, 1, tp)
        reads = p.kv_overhead * per_replica_token_kv_read_bytes(m, history, prec, 1, tp)

    # Fused prefill reads the cached prefix once (a lower bound on re-reads).
    # Decode reads the history per query. Fixed state advances once per pass.
    cache = row * tokens
    if not projection_only:
        cache += reads * (batch if prefill else tokens)
        cache += state * batch * (1 if prefill and not prefix else 2)

    attention = 0.0
    if not projection_only and p.draft_query_heads:
        if prefill:
            pairs = _causal_attention_pairs(context, p.draft_window) - _causal_attention_pairs(
                prefix, p.draft_window
            )
        else:
            pairs = positions * (min(context, p.draft_window) if p.draft_window else context)
        layer_pairs = p.draft_layers * pairs
        if p.draft_full_layers:
            full_pairs = (
                _causal_attention_pairs(context, 0) - _causal_attention_pairs(prefix, 0)
                if prefill
                else positions * context
            )
            layer_pairs += p.draft_full_layers * (full_pairs - pairs)
        attention = 4 * batch * p.draft_query_heads * p.draft_head_dim * layer_pairs
        if recurrent := p.draft_recurrent:
            # Matrix-vector prediction, rank-one update and readout.
            attention += (
                6 * tokens * recurrent.layers * recurrent.value_heads * recurrent.head_dim**2
            )

    elif p.kv_overhead:
        # Without query geometry, scale the target query work just as for KV.
        # The final visible context bounds causal prompt attention from above.
        attention = p.kv_overhead * _decode_attention_work(m, tokens, context, 1)

    if p.sequential_stages > 1:
        if prefill:
            # Warm every module once. On decode, step i reads only stage i.
            weights *= p.sequential_stages
            linear *= p.sequential_stages
        else:
            cache /= p.sequential_stages
            attention /= p.sequential_stages
    memory = (weights + cache) / (g.effective_bw * eff.bw_eff)
    compute = (linear / draft_flops(g, m, prec, spec) + attention / g.bf16) / (tp * eff.comp_eff)
    return max(memory, compute)
