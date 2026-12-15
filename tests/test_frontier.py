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


def test_aa_estimates_use_independent_scales_and_holdouts():
    from data.elo import AA_INPUTS, AA_REFERENCE, calibration, estimate

    assert "aa_legacy" not in AA_INPUTS
    assert all(estimate(k, aa=True) is None for k in AA_REFERENCE)
    assert estimate("hy-memory-30b-a3b", aa=True) is None
    assert "Arena Text Elo 1288" in estimate("gpt-oss-20b", aa=True)["sources"]
    assert estimate("ternary-bonsai-2-9b", aa=True)["sources"] == ["GPQA Diamond 69.9"]
    report = calibration(aa=True)
    assert report["n"] >= 50 and 0 < report["mae"] < report["baseline"]
    client = create_test_app().test_client()
    rows = client.get("/api/frontier?gpu=DGX_SPARK&count=1&floor=50").get_json()["rows"]
    assert any(r["aa_estimate"] for r in rows)
    assert all(r["aa"] is None or r["aa_estimate"] is None for r in rows)


def test_paired_quantization_losses_and_transfer_limits():
    from data.artifacts import artifact_options
    from data.quantization_quality import quantization_loss

    def losses(key, precision):
        m = MODELS[key]
        return [quantization_loss(m, o) for o in artifact_options(m) if o["precision"] == precision]

    assert losses("g31", "bf16")[0]["elo"] == 0
    gemma = losses("g31", "nvfp4")[0]
    assert (gemma["elo"], gemma["aa"]) == (1.6, 0.4)
    assert "Paired" in gemma["basis"]
    assert "proxy" in losses("q9", "mxfp4")[0]["basis"]
    assert {q["elo"] for q in losses("qwen38-27b", "nvfp4")} == {0.9, 3.2}
    assert losses("gpt-oss-20b", "mxfp4")[0]["elo"] == 0
    assert losses("gpt-oss-20b", "bf16")[0]["elo"] is None
    assert losses("ternary-bonsai-2-2b", "nvfp4")[0]["elo"] is None
    assert losses("nemotron35-lightning", "nvfp4")[0]["elo"] == 0
    assert losses("nemotron35-super-vl", "fp8")[0]["elo"] is None


def test_elo_correction_improves_both_sparse_and_rich_publisher_holdouts():
    from statistics import mean, median

    from data.elo import FAMILY, INPUTS, ORIGINAL_INPUTS, RATINGS, estimate, predict, validation

    errors = validation(INPUTS, catalog_only=True)
    for sparse in (True, False):
        before, after = [], []
        for key, error, _ in errors:
            votes = predict(key, INPUTS, FAMILY[key])
            if (len(predict(key, ORIGINAL_INPUTS, FAMILY[key], prior=True)) == 1) == sparse:
                before.append(abs(RATINGS[key] - median(votes.values())))
                after.append(error)
        assert mean(after) < mean(before)
    assert mean(e for _, e, _ in errors) < 30
    assert "Active size outside training range" in estimate("q08")["sources"]
    assert "Vintage 2026-02" in estimate("q9")["sources"]


def test_elo_holdout_excludes_publisher_from_both_stages(monkeypatch):
    from data.elo import FAMILY, RATINGS, _correction, fit

    group = FAMILY["g31"]
    expected = _correction(group)
    assert expected is not None
    for key, publisher in FAMILY.items():
        if publisher == group:
            monkeypatch.setitem(RATINGS, key, RATINGS[key] + 500)
    fit.cache_clear()
    _correction.cache_clear()
    try:
        assert _correction(group) == expected
    finally:
        fit.cache_clear()
        _correction.cache_clear()


def test_elo_snapshot_identity_sources_and_reference_bounds():
    import csv
    from pathlib import Path

    from data import elo

    root = Path(elo.__file__).parent
    with (root / "elo_benchmarks.csv").open(encoding="utf-8") as file:
        seen = set()
        for row in csv.DictReader(file):
            key = row["key"]
            assert key not in seen
            seen.add(key)
            assert any(row[s] for s in elo.EXTRA_SCALES)
            for scale in elo.EXTRA_SCALES:
                assert bool(row[scale]) == bool(row[scale + "_source"])
            if key.startswith("external:"):
                assert key == "external:" + row["arena_name"]
                assert row["arena_name"] not in elo.ARENA_KEYS
            elif row["elo"]:
                assert ARENA_TEXT[key] == (row["arena_name"], int(row["elo"]))
            else:
                assert key in MODELS and key not in elo.RATINGS
            if row["elo"]:
                assert int(row["elo"]) == elo.RATINGS[key]
                assert row["organization"] == elo.FAMILY[key]
    with (root / "arena_text_support.csv").open(encoding="utf-8") as file:
        support = {r["key"]: r for r in csv.DictReader(file)}
    assert support.keys() == ARENA_TEXT.keys()
    for key, r in support.items():
        score = float(r["rating"])
        assert ARENA_TEXT[key] == (r["arena_name"], round(score))
        assert float(r["rating_lower"]) < score < float(r["rating_upper"])
        assert int(r["vote_count"]) > 0


def test_expanded_data_improves_same_models_with_same_calibration():
    from statistics import mean, median

    from data import elo

    assert not elo.EXTRA_SCALES.keys() & set(elo.AA_INPUTS)
    assert elo.EVIDENCE["tiny-aya-global"]["lcr"] == 0
    assert elo.EVIDENCE["q9"]["lcr"] == 70
    assert elo.EVIDENCE["g12"]["eq3"] == 1415.6
    assert "lcr" not in elo.EVIDENCE["mimo-v2.6-pro-rl"]
    old, new = [], []
    for key, error, _ in elo.validation(elo.INPUTS, catalog_only=True):
        group = elo.FAMILY[key]
        votes = elo.predict(key, elo.PRIOR_INPUTS, group, prior=True)
        prior = elo._adjusted_elo(key, median(votes.values()), group, prior=True)
        old.append(abs(prior - elo.RATINGS[key]))
        new.append(error)
    assert len(new) == len(ARENA_TEXT)
    assert mean(new) < 0.95 * mean(old)
    assert sum(a < b for a, b in zip(new, old)) > len(new) / 2


def test_supplement_extends_calibration_without_changing_aa_or_double_counting_code():
    from data import elo

    assert elo.fit("mmlu_pro", prior=True)[2] == 67.84
    assert elo.fit("mmlu_pro")[2] == 29.06
    assert elo.EVIDENCE["glm45a"]["mmlu_pro"] == 81.4
    assert elo.EVIDENCE["q08"]["terminal"] == 0
    assert "clipped" not in elo.estimate("apertus15-8b")["sources"][0]
    assert "swe" in elo.predict("dv24", elo.INPUTS)
    assert "swe" in elo.predict("q9", ["swe"])
    assert "swe" not in elo.predict("q9", elo.INPUTS)
    assert "terminal" in elo.predict("q9", elo.INPUTS)
    assert elo.calibration(aa=True)["mae"] == 5.9
    for (key, scale), source in elo.SUPPLEMENT.items():
        assert source and scale not in elo.PRIOR_EVIDENCE[key]
        assert scale not in elo.predict(key, elo.AA_INPUTS, aa=True)
        if source.startswith("card: "):
            assert source.removeprefix("card: ") in elo.OPEN_MODEL_ARCHITECTURE_SOURCES
