from app_factory import create_test_app

from calc import compute_decode
from data import GPUS, MODELS
from data.arena import ARENA_TEXT
from presentation.frontier import _capacity
from state import PlannerState


def test_capacity_checks_exact_floor_and_memory_boundary():
    state = PlannerState()
    model, gpu = MODELS["l8"], GPUS["H100"]

    def decode(users):
        return compute_decode(
            model,
            1,
            1,
            users,
            1,
            gpu,
            state.mu,
            state.profiled_non_kv_gb,
            "bf16",
            state.in_dist,
            state.out_dist,
            state.decode_efficiency,
        )

    args = state, model, gpu, "bf16", 1, 1
    point = decode(12)
    assert _capacity(*args, point.per_user_tps, 1) == (12, point.per_user_tps)
    assert _capacity(*args, point.per_user_tps + 0.00001, 1)[0] < 12
    assert _capacity(*args, 0.01, 1)[0] == point.max_slots
    assert _capacity(*args, point.per_user_tps, 13) == (0, 0)


def test_frontier_includes_unrated_models_and_filters_at_speed():
    client = create_test_app().test_client()
    page = client.get("/frontier")
    assert page.status_code == 200 and "/picker/model" not in page.text
    assert ARENA_TEXT.keys() <= MODELS.keys()
    url = "/api/frontier?gpu=H100&count=2&floor="
    rows = client.get(url + "50").get_json()["rows"]
    variants = {(row["key"], row["artifact_id"]): row for row in rows}
    assert len(variants) == len(rows)
    gemma = [r for r in rows if r["key"] == "g31"]
    assert {r["precision"] for r in gemma} == {"bf16", "fp8", "nvfp4", "mxfp4"}
    assert {r["elo"] for r in gemma} == {1443}
    assert len({r["users"] for r in gemma}) > 1
    assert len([r for r in rows if r["key"] == "qwen38-27b" and r["precision"] == "nvfp4"]) == 2
    assert any(row["elo"] is None for row in rows)
    for (key, _), row in variants.items():
        m = MODELS[key]
        assert not (m.hidden or m.is_embedding_model or m.is_asr_model or m.is_decision_model)
        assert row["users"] >= 1 and row["speed"] >= 50
    faster = client.get(url + "200").get_json()["rows"]
    assert 0 < len(faster) < len(rows)
    assert all(r["users"] <= variants[r["key"], r["artifact_id"]]["users"] for r in faster)
    assert not client.get(url + "10000000").get_json()["rows"]
    for floor in ("nan", "inf", "0", "-1", "bad"):
        assert client.get(url + floor).status_code == 400
    assert client.get("/api/frontier?gpu=unknown&count=1&floor=50").status_code == 400


def test_estimated_elo_is_separate_and_shared_across_artifacts():
    from data.elo import EVIDENCE, estimate

    assert all(estimate(key) is None for key in ARENA_TEXT)
    assert all(k in MODELS or k.startswith("external:") for k in EVIDENCE)
    assert estimate("hy-memory-30b-a3b") is None
    assert "clipped" in estimate("ternary-bonsai-2-2b")["sources"][0]
    client = create_test_app().test_client()
    rows = client.get("/api/frontier?gpu=H100&count=2&floor=50").get_json()["rows"]
    q9 = [r for r in rows if r["key"] == "q9"]
    assert len(q9) > 1
    assert all(r["elo"] is None and r["elo_estimate"] == estimate("q9") for r in q9)
    assert all(r["elo_estimate"] is None for r in rows if r["elo"] is not None)


def test_publisher_validation_and_pairwise_correlations():
    from data.elo import CATALOG, FAMILY, INPUTS, RATINGS, calibration, fit, ranks, validation

    assert ranks([1, 4, 4, 6]) == [0, 1.5, 1.5, 3]
    assert CATALOG <= FAMILY.keys()
    assert len(RATINGS) > 200
    assert fit("aa_legacy", "zai") != fit("aa_legacy")
    folds = validation(INPUTS, catalog_only=True)
    assert {k for k, _, _ in folds} == set(ARENA_TEXT)
    report = calibration()
    assert report["mae"] < report["baseline"]
    assert report["p90"] >= report["mae"]
    assert all(-1 <= r <= 1 and -1 <= rho <= 1 for _, _, r, rho, _, _ in report["scales"])
