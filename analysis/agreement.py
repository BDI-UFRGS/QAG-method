#!/usr/bin/env python3
"""Agreement between a reference rater and other raters (human annotators or the LLM judge).

Rating files: {"annotator": name, "ratings": [{"id", <criterion>: <level>, ...}]}; judge.py writes
the same shape. Criteria and levels come from the "judge" section of the config, levels ordered
from best to worst. For each criterion: exact agreement, linearly weighted kappa, ordinal
Krippendorff's alpha, and Cohen's kappa and Gwet's AC1 with two classes (best level vs the rest),
with 95% percentile bootstrap intervals; precision and recall of the other rater in finding
problems (not the best level). Also the acceptance rates (strict: best level in every criterion;
with reservations: no worst level) with Wilson intervals, and the agreement on accepting.
Only numbers and ids are printed.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import Config, load_json  # noqa: E402

BOOTSTRAP = 2000


def weighted_kappa(a: list[int], b: list[int], k: int) -> float | None:
    n = len(a)
    weight = [[1 - abs(i - j) / (k - 1) for j in range(k)] for i in range(k)]
    observed = sum(weight[x][y] for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    expected = sum(weight[i][j] * pa[i] / n * pb[j] / n for i in range(k) for j in range(k))
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def cohen_kappa(a: list, b: list) -> float | None:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    expected = sum(pa[c] / n * pb[c] / n for c in set(a) | set(b))
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def gwet_ac1(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = Counter(a), Counter(b)
    expected = sum(p * (1 - p) for p in ((pa[c] + pb[c]) / (2 * n) for c in (True, False)))
    return None if expected >= 1 else (observed - expected) / (1 - expected)


def krippendorff_ordinal(a: list[int], b: list[int], k: int) -> float | None:
    coincidence = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        coincidence[x][y] += 1
        coincidence[y][x] += 1
    totals = [sum(row) for row in coincidence]
    n = sum(totals)

    def delta(c: int, d: int) -> float:
        low, high = min(c, d), max(c, d)
        return (sum(totals[low:high + 1]) - (totals[low] + totals[high]) / 2) ** 2

    observed = sum(coincidence[c][d] * delta(c, d) for c in range(k) for d in range(k))
    expected = sum(totals[c] * totals[d] * delta(c, d) for c in range(k) for d in range(k)) / (n - 1)
    return None if expected == 0 else 1 - observed / expected


def bootstrap(metric, a: list, b: list) -> tuple[float, float] | None:
    """Percentile interval; resamples items, keeping both raters' marks together. None if over half are undefined."""
    rng = random.Random(42)
    indexes = range(len(a))
    values = []
    for _ in range(BOOTSTRAP):
        sample = [rng.choice(indexes) for _ in indexes]
        value = metric([a[i] for i in sample], [b[i] for i in sample])
        if value is not None:
            values.append(value)
    if len(values) < BOOTSTRAP / 2:
        return None
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def wilson(successes: int, n: int) -> tuple[float, float]:
    z = 1.96
    center = (successes + z * z / 2) / (n + z * z)
    half = z * math.sqrt(successes * (n - successes) / n + z * z / 4) / (n + z * z)
    return center - half, center + half


def fmt(value: float | None, interval: tuple[float, float] | None = None) -> str:
    if value is None:
        return "undefined"
    return f"{value:.2f}" + (f" [{interval[0]:.2f}; {interval[1]:.2f}]" if interval else "")


def ratio(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} = {numerator / denominator:.0%}" if denominator else "undefined (0 cases)"


def load_ratings(path: Path, criteria: list[str], levels: list[str]) -> tuple[str, dict[str, dict]]:
    data = load_json(path)
    ratings = {r["id"]: r for r in data["ratings"] if "error" not in r}
    invalid = [i for i, r in ratings.items() if any(r.get(c) not in levels for c in criteria)]
    if invalid:
        sys.exit(f"{path.name}: marks outside the levels in {', '.join(sorted(invalid)[:10])}")
    return data.get("annotator", path.stem), ratings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path, help="Ratings taken as reference (e.g. the domain expert).")
    parser.add_argument("others", type=Path, nargs="+", help="Ratings compared with the reference.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    settings = Config(args.config).section("judge")
    criteria, levels = settings["criteria"], settings["levels"]
    best, worst, k = levels[0], levels[-1], len(levels)
    rank = {level: k - 1 - i for i, level in enumerate(levels)}  # ordinal rank: worst = 0
    rules = {"strict": lambda r: all(r[c] == best for c in criteria),
             "with_reservations": lambda r: all(r[c] != worst for c in criteria)}
    ref_name, reference = load_ratings(args.reference, criteria, levels)

    for path in args.others:
        name, other = load_ratings(path, criteria, levels)
        common = sorted(set(reference) & set(other))
        if not common:
            sys.exit(f"{path.name}: no item in common with the reference.")
        print(f"\n===== {name} x {ref_name}: {len(common)} items in common "
              f"({len(set(reference) - set(other))} reference items missing) =====")
        for label, rule in rules.items():
            for who, ratings in ((ref_name, reference), (name, other)):
                count = sum(rule(ratings[i]) for i in common)
                low, high = wilson(count, len(common))
                print(f"  acceptable {label}, {who}: {count}/{len(common)} = {count / len(common):.1%} "
                      f"[95% CI {low:.1%}; {high:.1%}]")
            a, b = [rule(other[i]) for i in common], [rule(reference[i]) for i in common]
            print(f"  acceptable {label}, agreement: exact {sum(x == y for x, y in zip(a, b)) / len(common):.1%} | "
                  f"kappa {fmt(cohen_kappa(a, b), bootstrap(cohen_kappa, a, b))} | "
                  f"AC1 {fmt(gwet_ac1(a, b), bootstrap(gwet_ac1, a, b))}")
        disagreements: dict[str, list[str]] = {}
        for criterion in criteria:
            ref = [reference[i][criterion] for i in common]
            oth = [other[i][criterion] for i in common]
            rr, ro = [rank[x] for x in ref], [rank[y] for y in oth]
            br, bo = [x == best for x in ref], [y == best for y in oth]
            print(f"\n{criterion}")
            print(f"  exact agreement: {sum(x == y for x, y in zip(ref, oth)) / len(common):.1%}")
            wk = lambda x, y: weighted_kappa(x, y, k)  # noqa: E731
            ka = lambda x, y: krippendorff_ordinal(x, y, k)  # noqa: E731
            print(f"  weighted kappa (linear): {fmt(wk(rr, ro), bootstrap(wk, rr, ro))}")
            print(f"  Krippendorff's alpha (ordinal): {fmt(ka(rr, ro), bootstrap(ka, rr, ro))}")
            print(f"  kappa, {best} x not-{best}: {fmt(cohen_kappa(br, bo), bootstrap(cohen_kappa, br, bo))}")
            print(f"  AC1, {best} x not-{best}: {fmt(gwet_ac1(br, bo), bootstrap(gwet_ac1, br, bo))}")
            table = Counter(zip(ref, oth))
            print(f"  table (rows: {ref_name}, columns: {name})")
            print("  " + " " * 14 + "".join(f"{level:>14}" for level in levels))
            for x in levels:
                print(f"  {x:>14}" + "".join(f"{table[(x, y)]:>14}" for y in levels))
            both = sum(not x and not y for x, y in zip(br, bo))
            print(f"  finding problems (not-{best}): precision {ratio(both, bo.count(False))} | "
                  f"recall {ratio(both, br.count(False))}")
            for i, x, y in zip(common, ref, oth):
                if x != y:
                    disagreements.setdefault(i, []).append(f"{criterion} ({ref_name}={x}, {name}={y})")
        print(f"\ndisagreements: {len(disagreements)} of {len(common)} items")
        for item_id in sorted(disagreements):
            print(f"  {item_id}: " + "; ".join(disagreements[item_id]))


if __name__ == "__main__":
    main()
