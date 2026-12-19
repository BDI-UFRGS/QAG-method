#!/usr/bin/env python3
"""Compares two retrieval runs question by question, from the --per-question files of bm25.py or dense.py.

For a rank column of each run (e.g. rank_field and rank_field_search): how many questions both, only
one or neither retrieve in the top k, and Hit@k of each run by quartile of the source field length.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def load(path: Path) -> dict[tuple[str, int], dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {(r["doc_id"], r["index"]): r for r in rows}


def hit(rank, k: int) -> bool:
    return rank is not None and rank <= k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("first", type=Path)
    parser.add_argument("first_column", help="Rank column of the first file, e.g. rank_field.")
    parser.add_argument("second", type=Path)
    parser.add_argument("second_column", help="Rank column of the second file, e.g. rank_field_search.")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    a, b = load(args.first), load(args.second)
    keys = sorted(set(a) & set(b))
    mismatched = sum(a[k]["question_hash"] != b[k]["question_hash"] for k in keys)
    if mismatched:
        raise SystemExit(f"{mismatched} questions differ between the files; were they run on the same dataset?")
    print(f"questions in common: {len(keys):,} (only in first: {len(set(a) - set(b)):,}, "
          f"only in second: {len(set(b) - set(a)):,})")
    pairs = [(hit(a[k][args.first_column], args.k), hit(b[k][args.second_column], args.k)) for k in keys]
    print(f"top {args.k}: both {sum(x and y for x, y in pairs):,} | only first {sum(x and not y for x, y in pairs):,} | "
          f"only second {sum(y and not x for x, y in pairs):,} | neither {sum(not x and not y for x, y in pairs):,}")

    sized = [k for k in keys if a[k].get("source_field_chars")]
    if len(sized) >= 4:
        cuts = statistics.quantiles([a[k]["source_field_chars"] for k in sized], n=4)
        print(f"Hit@{args.k} by quartile of the source field length (characters):")
        for q in range(4):
            low = cuts[q - 1] if q else 0
            high = cuts[q] if q < 3 else float("inf")
            group = [k for k in sized if (q == 0 or low < a[k]["source_field_chars"]) and a[k]["source_field_chars"] <= high]
            if group:
                first = sum(hit(a[k][args.first_column], args.k) for k in group) / len(group)
                second = sum(hit(b[k][args.second_column], args.k) for k in group) / len(group)
                print(f"  Q{q + 1} ({low:,.0f}-{high:,.0f}): first {first:.1%} | second {second:.1%} (n = {len(group):,})")


if __name__ == "__main__":
    main()
