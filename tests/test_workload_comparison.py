"""Compare mode pairs A's and B's use cases and names what B changes."""

import copy

from domain.demand import set_company_size
from planner_service import create_default_state
from presentation.compare import workload_comparison
from presentation.formatting import fmt_share


def _pair():
    a = create_default_state()
    return a, copy.deepcopy(a)


def test_identical_configs_have_no_changes():
    a, b = _pair()
    rows = workload_comparison(a, b)
    assert len(rows) == len(a.projects) > 1
    assert all(row["a"].name == row["b"].name and not row["changes"] for row in rows)


def test_volume_arrival_lock_and_definition_changes_are_named():
    a, b = _pair()
    b.projects[0].scale_value *= 1.5
    b.projects[1].batch_eligible = not a.projects[1].batch_eligible
    b.projects[2].prefix_hit_rate += 0.1
    rows = workload_comparison(a, b)
    assert rows[0]["changes"] == ["+50% volume"] and rows[0]["differs"] == ["volume"]
    assert rows[1]["changes"] == ["other hours"] and rows[1]["differs"] == ["when"]
    assert rows[2]["changes"] == ["definition"]
    assert all(not row["changes"] for row in rows[3:])


def test_company_size_changes_every_unlocked_volume():
    a, b = _pair()
    for state in (a, b):
        state.projects[0].scale_locked = True
    set_company_size(b, a.company_size * 2)
    rows = workload_comparison(a, b)
    assert rows[0]["changes"] == []
    assert all(r["changes"] == ["+100% volume"] for r in rows[1:] if r["a"].scale_value)


def test_unpaired_and_repeated_use_cases_each_keep_a_row():
    a, b = _pair()
    a.projects.append(copy.deepcopy(a.projects[0]))
    removed = b.projects.pop(1)
    extra = copy.deepcopy(b.projects[0])
    extra.name = "Only here"
    b.projects.append(extra)
    rows = workload_comparison(a, b)
    assert [r["a"].name for r in rows if r["changes"] == ["only in A"]] == [
        removed.name,
        a.projects[0].name,
    ]
    assert rows[-1]["b"] is extra and rows[-1]["changes"] == ["only in B"]
    assert sum(r["b"] is not None for r in rows) == len(b.projects)


def test_share_never_hides_a_small_remainder():
    assert [fmt_share(v) for v in (0, 0.2, 41.4, 99.7, 100)] == ["0%", "<1%", "41%", ">99%", "100%"]
