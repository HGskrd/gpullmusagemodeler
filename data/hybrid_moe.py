"""Tensor inventory for hybrid Gated DeltaProduct / sparse MQA decoders."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache

from .specs import MXFP4_WEIGHT_BPP


@dataclass(frozen=True)
class HybridWeights:
    """Logical elements before TP. Replicated columns are additional to sharded ones."""

    bf16: int = 0
    fp8: int = 0
    replicated_bf16: int = 0
    replicated_fp8: int = 0
    experts: int = 0  # all routed experts, before top-k selection
    auxiliary: int = 0  # sharded BF16 convolution and scalar weights
    replicated_aux: int = 0  # norms and residual connections
    biases: int = 0  # FP32 router biases

    def __add__(self, other: HybridWeights) -> HybridWeights:
        return HybridWeights(
            *(getattr(self, f.name) + getattr(other, f.name) for f in fields(self))
        )

    def matrices(self, tp: int, expert_fraction: float) -> tuple[float, float, float]:
        """BF16, MXFP8 and routed MXFP4 matmul parameters on one rank."""
        return (
            self.bf16 / tp + self.replicated_bf16,
            self.fp8 / tp + self.replicated_fp8,
            self.experts * expert_fraction / tp,
        )

    def bytes(self, tp: int, bpp: float | None = None, expert_fraction: float = 1.0) -> float:
        """Native mixed storage, or a homogeneous conversion estimate."""
        bf16, fp8, routed = self.matrices(tp, expert_fraction)
        aux = self.auxiliary / tp + self.replicated_aux
        if bpp is not None:
            return (bf16 + fp8 + routed + aux + self.biases) * bpp
        return (bf16 + aux) * 2 + fp8 * (33 / 32) + routed * MXFP4_WEIGHT_BPP + self.biases * 4


@dataclass(frozen=True)
class HybridMoE:
    pattern: str
    gdp: HybridWeights
    sparse: HybridWeights
    dense: HybridWeights
    moe: HybridWeights
    draft: HybridWeights
    vision_params: int
    vocab_size: int = 262_144
    residual_streams: int = 3

    @property
    def blocks(self) -> int:
        return self.pattern.count("M") + self.pattern.count("*")

    @property
    def routed_layers(self) -> int:
        return self.pattern.count("E")

    def stage_patterns(self, pp: int) -> tuple[str, ...]:
        """Keep each FFN with its preceding mixer in a contiguous decoder block."""
        return _stage_patterns(self.pattern, self.blocks, pp)

    def stages(self, pp: int) -> tuple[HybridWeights, ...]:
        return _stages(self, pp)

    def stage_bytes(self, hidden: int, tp: int, pp: int, bpp: float | None) -> tuple[float, ...]:
        # Vision and input embeddings live on the first stage, logits on the last.
        # The final norm and residual readout are replicated across tensor ranks.
        parts = [layer.bytes(tp, bpp) for layer in self.stages(pp)]
        size = bpp or 2
        parts[0] += (self.vision_params + self.vocab_size * hidden) * size / tp
        parts[-1] += (self.vocab_size * hidden / tp + hidden + self.residual_streams) * size
        return tuple(parts)


@lru_cache(maxsize=256)
def _stage_patterns(pattern: str, blocks: int, pp: int) -> tuple[str, ...]:
    starts = [i for i, symbol in enumerate(pattern) if symbol in "M*"]
    starts.append(len(pattern))
    boundaries = [starts[i * blocks // pp] for i in range(pp + 1)]
    return tuple(pattern[a:b] for a, b in zip(boundaries, boundaries[1:]))


@lru_cache(maxsize=256)
def _stages(topology: HybridMoE, pp: int) -> tuple[HybridWeights, ...]:
    layers = {
        "M": topology.gdp,
        "*": topology.sparse,
        "E": topology.moe,
        "-": topology.dense,
    }
    return tuple(
        sum((layers[symbol] for symbol in stage), HybridWeights())
        for stage in topology.stage_patterns(pp)
    )


def mistral5_topology(
    pattern: str,
    hidden: int,
    heads: int,
    index_heads: int,
    gdp_heads: int,
    latent: int,
    intermediate: int,
    vision_params: int,
    *,
    scaled: bool,
    draft_shortcut: bool,
) -> HybridMoE:
    """Pinned params.json and tensor layouts in Mistral's vLLM fork (2026-12-18).

    See gdp.py, sparse_mqa.py, indexer.py, moe.py and mtp.py under
    vllm/models/mistral/mistral_large5/nvidia at 16916ca8d880553d3fa46e40715654c1b6d2f2c3.
    """

    def projections(sharded: int, replicated: int = 0) -> HybridWeights:
        if scaled:
            return HybridWeights(fp8=sharded, replicated_fp8=replicated)
        return HybridWeights(bf16=sharded, replicated_bf16=replicated)

    # Q and three K/V pairs, output gate + projection, decay and beta.
    conv = 128 + 3 * (128 + 64)
    gdp = HybridWeights(
        bf16=hidden * gdp_heads * (conv + 2 * 64 + 4),
        auxiliary=gdp_heads * (4 * conv + 64 + 2),
        replicated_aux=hidden + 9,
    )
    # Single K/V head and entire indexer run on each rank. Only query/output
    # and shared FFN matrices shard. The indexer's K and scores stay BF16.
    attention = projections(2 * hidden * heads * 256, hidden * (512 + 128 * index_heads))
    attention += HybridWeights(replicated_bf16=hidden * (128 + index_heads))
    sparse = attention + HybridWeights(replicated_aux=3 * hidden + 256 + 9)
    dense = projections(2 * hidden * (4 * hidden)) + HybridWeights(replicated_aux=hidden + 9)
    # Replicated router and bottleneck projections flank TP-sharded experts.
    experts = projections(2 * hidden * intermediate) + HybridWeights(
        replicated_bf16=hidden * (512 + 2 * latent),
        experts=512 * 2 * latent * intermediate,
        biases=512,
    )
    moe = experts + HybridWeights(replicated_aux=2 * hidden + latent + 12)
    draft = (
        attention
        + experts
        + projections(2 * hidden * hidden)
        + HybridWeights(
            replicated_aux=(7 + int(draft_shortcut)) * hidden + 256 + latent,
        )
    )
    return HybridMoE(pattern, gdp, sparse, dense, moe, draft, vision_params)
