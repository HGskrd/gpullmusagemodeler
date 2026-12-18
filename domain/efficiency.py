"""Domain efficiency."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EfficiencyParams:
    bw_eff: float = 0.80
    comp_eff: float = 0.75
    overhead: float = 0.08
    kv_slack: float = 0.02
    paged_oh: float = 0.10
    ar_overlap: float = 0.30
    moe_imbalance: float = 1.15
    sched_budget: int = 16384
    pd_interference: float = 0.0  # Added for UI
    shortcut_overlap: float = 0.0
