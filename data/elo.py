"""Frontier-only estimates. Never feed projected Elo into deployment decisions."""

import csv
from functools import lru_cache
from math import log
from pathlib import Path
from statistics import correlation, linear_regression, mean, median, pstdev, quantiles

from .arena import ARENA_TEXT
from .model_sources import OPEN_MODEL_ARCHITECTURE_SOURCES
from .models import MODELS

EXTRA_SCALES = {
    "open_llm": "Open LLM Leaderboard v2",
    "eq3": "EQ-Bench 3",
    "writing": "Creative Writing v3",
    "lcr": "AA Long Context Reasoning (%)",
}
SCALES = {
    **EXTRA_SCALES,
    "webdev": "Arena WebDev",
    "agent": "Arena Agent",
    "vision": "Arena Vision",
    "document": "Arena Document",
    "search": "Arena Search",
    "aa_legacy": "Planner AA (includes proxies)",
    "aa_v5": "AA v5",
    "gpqa": "GPQA Diamond",
    "terminal": "Terminal-Bench 2.1",
    "mmlu_pro": "MMLU-Pro",
    "livebench": "LiveBench task mean",
    "swe": "SWE-bench Verified",
}
with Path(__file__).with_name("elo_evidence.csv").open(encoding="utf-8") as file:
    EVIDENCE = {
        row["key"]: {scale: float(row[scale]) for scale in SCALES if row.get(scale)}
        for row in csv.DictReader(file)
    }

RATINGS = {key: score for key, (_, score) in ARENA_TEXT.items()}
CATALOG = set(RATINGS)
FAMILY: dict[str, str] = {}
# Supplement the local catalog with exact-name leaderboard overlaps. Group
# validation by publisher, including every external checkpoint in that fold.
ARENA_KEYS = {name: k for k, (name, _) in ARENA_TEXT.items()}
with Path(__file__).with_name("arena_overlap.csv").open(encoding="utf-8") as file:
    for row in csv.DictReader(file):
        key = ARENA_KEYS.get(row["name"], "external:" + row["name"])
        FAMILY[key] = row["organization"]
        if key not in CATALOG:
            RATINGS[key] = int(row["elo"])
        EVIDENCE.setdefault(key, {}).update({s: float(row[s]) for s in SCALES if row.get(s)})


ORIGINAL_RATINGS = frozenset(RATINGS)

# Join the independent benchmark snapshot by reviewed checkpoint identity.
# Only external rows can introduce new targets. Catalog ratings stay authoritative.
with Path(__file__).with_name("elo_benchmarks.csv").open(encoding="utf-8") as file:
    for row in csv.DictReader(file):
        key = row["key"]
        if key.startswith("external:"):
            RATINGS.setdefault(key, int(row["elo"]))
            FAMILY.setdefault(key, row["organization"])
        EVIDENCE.setdefault(key, {}).update({s: float(row[s]) for s in EXTRA_SCALES if row[s]})


# AA v5 has a different scale. Use it as an input rather than pooling it
# with the planner's earlier index. Only published Elo can be an AA input.
AA_REFERENCE = {k: r["aa_legacy"] for k, r in EVIDENCE.items() if "aa_legacy" in r}
for _key in CATALOG:
    EVIDENCE[_key]["elo"] = RATINGS[_key]
AA_GROUP: dict[str, str] = {}
for _key in AA_REFERENCE:
    _source = OPEN_MODEL_ARCHITECTURE_SOURCES.get(_key)
    _org = _source.repository.split("/")[3].lower() if _source else "mistralai"
    AA_GROUP[_key] = {"cohereforai": "coherelabs", "meta-models": "meta-llama"}.get(_org, _org)


# Freeze the earlier snapshot for AA, quantization sensitivity and backtests.
# New measurements only fill gaps and may never introduce target ratings.
PRIOR_EVIDENCE = {k: row.copy() for k, row in EVIDENCE.items()}
SUPPLEMENT: dict[tuple[str, str], str] = {}
with Path(__file__).with_name("elo_supplement.csv").open(encoding="utf-8") as file:
    for row in csv.DictReader(file):
        key, scale = row["key"], row["scale"]
        value = float(row["percent"])
        if (
            scale in EVIDENCE[key]
            or scale not in {"gpqa", "terminal", "mmlu_pro", "swe"}
            or not 0 <= value <= 100
        ):
            raise ValueError(f"Invalid supplemental benchmark: {key} {scale}")
        EVIDENCE[key][scale] = value
        SUPPLEMENT[key, scale] = row["source"]


def _target(aa: bool):
    return (AA_REFERENCE, AA_GROUP) if aa else (RATINGS, FAMILY)


@lru_cache(maxsize=512)
def fit(
    scale: str, exclude: str = "", *, aa: bool = False, prior: bool = False
) -> tuple[float, float, float, float] | None:
    ratings, groups = _target(aa)
    evidence = PRIOR_EVIDENCE if aa or prior else EVIDENCE
    pairs = [
        (evidence[k][scale], rating)
        for k, rating in ratings.items()
        if scale in evidence.get(k, {}) and groups.get(k, k) != exclude
    ]
    if len(pairs) < 6 or len({x for x, _ in pairs}) < 2:
        return None
    x, y = zip(*pairs)
    slope, intercept = linear_regression(x, y)
    return slope, intercept, min(x), max(x)


def predict(
    key: str, scales: list[str], exclude: str = "", *, aa: bool = False, prior: bool = False
) -> dict[str, float]:
    estimates = {}
    evidence = PRIOR_EVIDENCE if aa or prior else EVIDENCE
    for scale, value in evidence.get(key, {}).items():
        if scale not in scales:
            continue
        model = fit(scale, exclude, aa=aa, prior=prior)
        if model:
            slope, intercept, lo, hi = model
            estimates[scale] = intercept + slope * min(hi, max(lo, value))
    # Give agentic coding one vote even when both suites are available.
    if "terminal" in estimates:
        estimates.pop("swe", None)
    return estimates


with Path(__file__).with_name("elo_vintage.csv").open(encoding="utf-8") as file:
    VINTAGE = {row["key"]: row["month"] for row in csv.DictReader(file)}


_TRAINING_SIZES = [MODELS[k].active_params for k in CATALOG if k in VINTAGE]
_TRAINING_MONTHS = [VINTAGE[k] for k in CATALOG if k in VINTAGE]


def _features(key: str, benchmark: float) -> tuple[float, ...]:
    year, month = map(int, VINTAGE[key].split("-"))
    # Allow different time trends for older checkpoints and the snapshot year.
    years = year - 2026 + (month - 1) / 12
    return benchmark, log(MODELS[key].active_params / 1e9), years, min(years, 0.0)


@lru_cache(maxsize=64)
def _correction(
    exclude: str, *, prior: bool = False
) -> tuple[float, tuple[tuple[float, float], ...]] | None:
    # Rebuild even the first-stage inputs without the held-out publisher.
    rows = []
    targets = []
    for key in sorted(CATALOG):
        if FAMILY.get(key, key) == exclude or key not in VINTAGE:
            continue
        votes = predict(key, PRIOR_INPUTS if prior else INPUTS, exclude, prior=prior)
        if votes:
            rows.append(_features(key, median(votes.values())))
            targets.append(RATINGS[key])
    if len(rows) < 10:
        return None

    # Ridge regression with a free intercept and unit L2 penalty. Coordinate
    # descent keeps this small four-column fit dependency-free.
    center = mean(targets)
    residual = [float(y - center) for y in targets]
    columns = []
    for values in zip(*rows):
        mu, sd = mean(values), pstdev(values) or 1.0
        columns.append((mu, sd, [(v - mu) / sd for v in values]))
    weights = [0.0] * len(columns)
    for _ in range(200):
        largest = 0.0
        for i, (_, _, x) in enumerate(columns):
            delta = (sum(v * r for v, r in zip(x, residual)) - weights[i]) / (
                1 + sum(v * v for v in x)
            )
            weights[i] += delta
            residual = [r - delta * v for r, v in zip(residual, x)]
            largest = max(largest, abs(delta))
        if largest < 1e-7:
            break
    return center, tuple((mu, w / sd) for w, (mu, sd, _) in zip(weights, columns))


def _adjusted_elo(key: str, benchmark: float, exclude: str = "", *, prior: bool = False) -> float:
    model = _correction(exclude, prior=prior) if key in VINTAGE else None
    if model is None:
        return benchmark
    center, terms = model
    return center + sum(
        (v - mu) * slope for v, (mu, slope) in zip(_features(key, benchmark), terms)
    )


def validation(
    scales: list[str], catalog_only: bool = False, *, aa: bool = False
) -> list[tuple[str, float, float]]:
    ratings, groups = _target(aa)
    evidence = PRIOR_EVIDENCE if aa else EVIDENCE
    results = []
    for key, score in ratings.items():
        if catalog_only and key not in CATALOG:
            continue
        group = groups.get(key, key)
        estimates = predict(key, scales, group, aa=aa)
        if estimates:
            baseline = median(
                v
                for k, v in ratings.items()
                if groups.get(k, k) != group and any(s in evidence.get(k, {}) for s in scales)
            )
            prediction = median(estimates.values())
            if not aa and set(scales) == set(INPUTS):
                prediction = _adjusted_elo(key, prediction, group)
            results.append((key, abs(score - prediction), abs(score - baseline)))
    return results


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [ordered.index(v) + (ordered.count(v) - 1) / 2 for v in values]


def stats(scale: str, *, aa: bool = False) -> tuple[int, float, float, float, float]:
    ratings, _ = _target(aa)
    evidence = PRIOR_EVIDENCE if aa else EVIDENCE
    x = [row[scale] for k, row in evidence.items() if k in ratings and scale in row]
    y = [float(ratings[k]) for k, row in evidence.items() if k in ratings and scale in row]
    errors = validation([scale], aa=aa)
    return (
        len(x),
        correlation(x, y),
        correlation(ranks(x), ranks(y)),
        mean(e for _, e, _ in errors) if errors else 0,
        mean(b for _, _, b in errors) if errors else 0,
    )


# Only use inputs observed on unrated checkpoints. This keeps validation from
# benefiting from Vision/Document/Search ratings unavailable on those models.
ORIGINAL_INPUTS = [
    "webdev",
    "agent",
    "aa_legacy",
    "aa_v5",
    "gpqa",
    "terminal",
    "mmlu_pro",
    "livebench",
]


PRIOR_INPUTS = [*ORIGINAL_INPUTS, *EXTRA_SCALES]
INPUTS = [*PRIOR_INPUTS, "swe"]
AA_INPUTS = ["elo" if s == "aa_legacy" else s for s in ORIGINAL_INPUTS]
AA_NAMES = {s: ("Arena Text Elo" if s == "elo" else SCALES[s]) for s in AA_INPUTS}


def estimate(key: str, *, aa: bool = False) -> dict | None:
    ratings, _ = _target(aa)
    if key in ratings or key.startswith("external:"):
        return None
    votes = predict(key, AA_INPUTS if aa else INPUTS, aa=aa)
    if not votes:
        return None
    sources = []
    for scale in votes:
        value = EVIDENCE[key][scale]
        model = fit(scale, aa=aa)
        limited = model is not None and not model[2] <= value <= model[3]
        name = AA_NAMES[scale] if aa else SCALES[scale]
        if not aa and (key, scale) in SUPPLEMENT:
            source = SUPPLEMENT[key, scale].split(":")[0]
            name += f" ({source})"
        sources.append(f"{name} {value:g}" + (" (clipped)" if limited else ""))
    score = median(votes.values())
    if not aa and key in VINTAGE and _correction("", prior=False) is not None:
        score = _adjusted_elo(key, score)
        size, month = MODELS[key].active_params, VINTAGE[key]
        sources.extend([f"{size / 1e9:.2f}B active", f"Vintage {month}"])
        if not min(_TRAINING_SIZES) <= size <= max(_TRAINING_SIZES):
            sources.append("Active size outside training range")
        if not min(_TRAINING_MONTHS) <= month <= max(_TRAINING_MONTHS):
            sources.append("Month outside training range")
    return {
        "score": round(score, 1) if aa else round(score),
        "sources": sources,
    }


@lru_cache(maxsize=2)
def calibration(*, aa: bool = False) -> dict:
    results = validation(AA_INPUTS if aa else INPUTS, catalog_only=not aa, aa=aa)
    decimals = 1 if aa else None
    errors = [e for _, e, _ in results]
    return dict(
        n=len(results),
        mae=round(mean(errors), decimals),
        baseline=round(mean(b for _, _, b in results), decimals),
        p90=round(quantiles(errors, n=10, method="inclusive")[-1], decimals),
        scales=[(name, *stats(s, aa=aa)) for s, name in (AA_NAMES if aa else SCALES).items()],
    )


def _comparison() -> None:
    with Path(__file__).with_name("arena_text_support.csv").open(encoding="utf-8") as file:
        support = {r["key"]: r for r in csv.DictReader(file)}
    print(
        "| Original coverage | Models | Original median MAE | Prior adjusted MAE | Expanded MAE | Improved vs prior |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    rows = []
    audit = []
    for key, error, _ in validation(INPUTS, catalog_only=True):
        group = FAMILY[key]
        votes = predict(key, ORIGINAL_INPUTS, group, prior=True)
        if not votes:
            continue
        raw = median(votes.values())
        prior_votes = predict(key, PRIOR_INPUTS, group, prior=True)
        prior = _adjusted_elo(key, median(prior_votes.values()), group, prior=True)
        rows.append((len(votes), abs(RATINGS[key] - raw), abs(RATINGS[key] - prior), error))
        expanded = predict(key, INPUTS, group)
        current = _adjusted_elo(key, median(expanded.values()), group)
        ref = support[key]
        lower, upper = float(ref["rating_lower"]), float(ref["rating_upper"])
        audit.append(
            (
                error,
                f"| {key} | {group} | {ref['vote_count']} | {lower:.1f}–{upper:.1f} | {RATINGS[key]} | {prior:.1f} | {current:.1f} | {error:.1f} |",
            )
        )
    for label, group_rows in [
        ("All", rows),
        ("One", [r for r in rows if r[0] == 1]),
        ("Multiple", [r for r in rows if r[0] > 1]),
    ]:
        if group_rows:
            _, raw_errors, old_errors, new_errors = zip(*group_rows)
            improved = sum(new < old for old, new in zip(old_errors, new_errors))
            print(
                f"| {label} | {len(group_rows)} | {mean(raw_errors):.1f} | {mean(old_errors):.1f} | {mean(new_errors):.1f} | {improved} |"
            )

    print("\n| Added scale | Rated pairs | Unrated models |")
    print("|---|---:|---:|")
    for scale, name in EXTRA_SCALES.items():
        matched = {k for k, row in EVIDENCE.items() if scale in row}
        print(f"| {name} | {len(matched & RATINGS.keys())} | {len(matched - RATINGS.keys())} |")

    print("\n| Supplemental measurements | Rated | Unrated | Unrated used in estimates |")
    print("|---|---:|---:|---:|")
    for scale in sorted({s for _, s in SUPPLEMENT}):
        matched = {k for k, s in SUPPLEMENT if s == scale}
        unrated = matched - RATINGS.keys()
        used = sum(scale in predict(k, INPUTS) for k in unrated)
        print(f"| {SCALES[scale]} | {len(matched) - len(unrated)} | {len(unrated)} | {used} |")

    external_errors = [
        error
        for key, error, _ in validation(INPUTS)
        if key not in ORIGINAL_RATINGS and key.startswith("external:")
    ]
    if external_errors:
        print(
            f"\nThe {len(external_errors)} newly matched external models have publisher-held-out "
            f"MAE of {mean(external_errors):.1f} Elo. These use only the benchmark median "
            "because catalog size and month data are unavailable."
        )

    print("\n### Catalog backtest, largest absolute errors first\n")
    print(
        "Arena bounds describe the published ratings. They are separate from prediction errors. Both estimates exclude the entire publisher.\n"
    )
    print(
        "| Model | Publisher | Votes | Arena bounds | Rating | Prior | Expanded | Absolute error |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for _, line in sorted(audit, reverse=True):
        print(line)


def matrix(rank: bool) -> None:
    columns = ["elo", *SCALES]
    records = [
        {**row, **({"elo": RATINGS[k]} if k in RATINGS else {})} for k, row in EVIDENCE.items()
    ]
    print("| Scale | " + " | ".join(columns) + " |")
    print("|---|" + "---:|" * len(columns))
    for a in columns:
        cells = []
        for b in columns:
            pairs = [(row[a], row[b]) for row in records if a in row and b in row]
            if len(pairs) < 3:
                cells.append("—")
                continue
            x, y = map(list, zip(*pairs))
            r = correlation(ranks(x), ranks(y)) if rank else correlation(x, y)
            cells.append(f"{r:.2f} ({len(pairs)})")
        print("| " + a + " | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    print("# Model frontier cross-correlations\n")
    print(
        "Reproduce with `python -m data.elo`. Each cell gives the coefficient and pairwise model count. Cells with fewer than three pairs are omitted. See [methods and sources](elo-methods.md).\n"
    )
    for rank in [False, True]:
        print("## " + ("Spearman" if rank else "Pearson") + "\n")
        matrix(rank)
        print()
    print("## Publisher holdouts\n")
    _comparison()
    print("\n### Single benchmarks before adjustment\n")
    print("| Scale | Pairs | Pearson | Spearman | Mean absolute error | Median baseline error |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, n, r, rho, err, base in calibration()["scales"]:
        print(f"| {name} | {n} | {r:.2f} | {rho:.2f} | {err:.1f} | {base:.1f} |")
    print("\n## Catalog predictions\n")
    print("| Model | Estimated Elo | Inputs |\n|---|---:|---|")
    for k in sorted(EVIDENCE):
        result = estimate(k)
        if result:
            print(f"| {k} | {result['score']} | {', '.join(result['sources'])} |")
