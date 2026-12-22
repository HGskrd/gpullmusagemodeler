"""Validated planner setting ranges shared by forms and commands."""

EFFICIENCY_SETTING_BOUNDS = {
    "prefill_bw_eff": (0.50, 1.00),
    "prefill_comp_eff": (0.50, 1.00),
    "prefill_overhead": (0.00, 0.25),
    "prefill_paged_oh": (0.00, 0.25),
    "prefill_ar_overlap": (0.00, 0.80),
    "decode_bw_eff": (0.50, 1.00),
    "decode_comp_eff": (0.50, 1.00),
    "decode_overhead": (0.00, 0.25),
    "decode_paged_oh": (0.00, 0.25),
    "decode_ar_overlap": (0.00, 0.80),
    "kv_slack": (0.00, 0.10),
    "moe_imbalance": (1.00, 2.00),
    "expert_reuse": (0.0, 1.0),
    "link_eff": (0.0, 1.0),
    "shortcut_overlap": (0.0, 1.0),
    "pd_interference": (0.00, 1.00),
    "spec_acceptance": (0.00, 0.99),
}

INTEGER_SETTING_BOUNDS = {"decode_sched_budget": (2048, 65536)}
