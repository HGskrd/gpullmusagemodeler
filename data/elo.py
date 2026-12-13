"""Frontier-only estimates. Never feed projected Elo into deployment decisions."""

import csv
from functools import lru_cache
from pathlib import Path
from statistics import correlation, linear_regression, mean, median, quantiles

from .arena import ARENA_TEXT

SCALES = {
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
keys = {name: k for k, (name, _) in ARENA_TEXT.items()}
with Path(__file__).with_name("arena_overlap.csv").open(encoding="utf-8") as file:
    for row in csv.DictReader(file):
        key = keys.get(row["name"], "external:" + row["name"])
        FAMILY[key] = row["organization"]
        if key not in CATALOG:
            RATINGS[key] = int(row["elo"])
        EVIDENCE.setdefault(key, {}).update({s: float(row[s]) for s in SCALES if row.get(s)})


@lru_cache(maxsize=512)
def fit(scale: str, exclude: str = "") -> tuple[float, float, float, float] | None:
    pairs = [
        (EVIDENCE[k][scale], rating)
        for k, rating in RATINGS.items()
        if scale in EVIDENCE.get(k, {}) and FAMILY.get(k, k) != exclude
    ]
    if len(pairs) < 6 or len({x for x, _ in pairs}) < 2:
        return None
    x, y = zip(*pairs)
    slope, intercept = linear_regression(x, y)
    return slope, intercept, min(x), max(x)


def predict(key: str, scales: list[str], exclude: str = "") -> dict[str, float]:
    estimates = {}
    for scale, value in EVIDENCE.get(key, {}).items():
        if scale not in scales:
            continue
        model = fit(scale, exclude)
        if model:
            slope, intercept, lo, hi = model
            estimates[scale] = intercept + slope * min(hi, max(lo, value))
    return estimates


def validation(scales: list[str], catalog_only: bool = False) -> list[tuple[str, float, float]]:
    results = []
    for key, score in RATINGS.items():
        if catalog_only and key not in CATALOG:
            continue
        group = FAMILY.get(key, key)
        estimates = predict(key, scales, group)
        if estimates:
            baseline = median(
                v
                for k, v in RATINGS.items()
                if FAMILY.get(k, k) != group and any(s in EVIDENCE.get(k, {}) for s in scales)
            )
            results.append((key, abs(score - median(estimates.values())), abs(score - baseline)))
    return results


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [ordered.index(v) + (ordered.count(v) - 1) / 2 for v in values]


def stats(scale: str) -> tuple[int, float, float, float, float]:
    x = [row[scale] for k, row in EVIDENCE.items() if k in RATINGS and scale in row]
    y = [float(RATINGS[k]) for k, row in EVIDENCE.items() if k in RATINGS and scale in row]
    errors = validation([scale])
    return (
        len(x),
        correlation(x, y),
        correlation(ranks(x), ranks(y)),
        mean(e for _, e, _ in errors) if errors else 0,
        mean(b for _, _, b in errors) if errors else 0,
    )


# Only use inputs observed on unrated checkpoints. This keeps validation from
# benefiting from Vision/Document/Search ratings unavailable on those models.
INPUTS = ["webdev", "agent", "aa_legacy", "aa_v5", "gpqa", "terminal", "mmlu_pro", "livebench"]


def estimate(key: str) -> dict | None:
    if key in RATINGS:
        return None
    votes = predict(key, INPUTS)
    if not votes:
        return None
    sources = []
    for scale in votes:
        value = EVIDENCE[key][scale]
        model = fit(scale)
        limited = model is not None and not model[2] <= value <= model[3]
        sources.append(f"{SCALES[scale]} {value:g}" + (" (clipped)" if limited else ""))
    return {"score": round(median(votes.values())), "sources": sources}


@lru_cache(maxsize=1)
def calibration() -> dict:
    results = validation(INPUTS, catalog_only=True)
    errors = [e for _, e, _ in results]
    return dict(
        n=len(results),
        mae=round(mean(errors)),
        baseline=round(mean(b for _, _, b in results)),
        p90=round(quantiles(errors, n=10, method="inclusive")[-1]),
        scales=[(name, *stats(s)) for s, name in SCALES.items()],
    )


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
