"""Resolved deployment topology shared between placement and calculation layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

from data import GPU
from domain.assignments import ModelAssignment
from engine.inference.results import MemoryResult


class ParallelLayout(NamedTuple):
    tp: int
    pp: int
    dp: int

    @property
    def gpu_count(self) -> int:
        return self.tp * self.pp * self.dp

    @classmethod
    def for_assignment(cls, am: ModelAssignment, phase: str = "decode") -> ParallelLayout:
        if phase == "prefill":
            return cls(am.prefill_tp, am.prefill_pp, am.prefill_dp)
        return cls(am.tp, am.pp, am.dp)


@dataclass(frozen=True)
class ResolvedAssignment:
    """One assignment with its GPU and phase-specific topology resolved."""

    assignment: ModelAssignment
    gpu_spec: GPU
    phase: str
    prefill_mem: MemoryResult | None = None
    decode_mem: MemoryResult | None = None

    @property
    def layout(self) -> ParallelLayout:
        return ParallelLayout.for_assignment(self.assignment, self.phase)

    @property
    def tp(self) -> int:
        return self.layout.tp

    @property
    def pp(self) -> int:
        return self.layout.pp

    @property
    def dp(self) -> int:
        return self.layout.dp

    def __getattr__(self, name: str) -> Any:
        return getattr(self.assignment, name)


@dataclass(frozen=True)
class Deployment:
    """All runnable assignments resolved for both prefill and decode phases."""

    prefill: tuple[ResolvedAssignment, ...]
    decode: tuple[ResolvedAssignment, ...]

    def for_phase(self, phase: str = "decode") -> tuple[ResolvedAssignment, ...]:
        return self.prefill if phase == "prefill" else self.decode
