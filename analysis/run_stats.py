#!/usr/bin/env python3
"""Run statistics of stages 2 and 3, from their progress files: model time, calls, tokens and output.

Model time is Ollama's total_duration for stage 2 and the seconds of each try for stage 3; wall-clock
time also includes the time between calls. Prints a summary; --json writes every number.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import read_progress  # noqa: E402


def describe(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {"mean": round(statistics.fmean(ordered), 2), "median": round(statistics.median(ordered), 2),
            "p90": round(ordered[int(0.9 * (len(ordered) - 1))], 2), "min": round(ordered[0], 2),
            "max": round(ordered[-1], 2)}


def hardware() -> dict[str, str | float | None]:
    def sysctl(name: str) -> str | None:
        try:
            return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    memory = sysctl("hw.memsize")
    return {"processor": sysctl("machdep.cpu.brand_string") or platform.processor(),
            "memory_gb": round(int(memory) / 1e9, 1) if memory else None, "system": platform.platform()}


def last_records(path: Path, key) -> list[dict]:
    """The last record of each item (a later run replaces an earlier error)."""
    return list({key(record): record for record in read_progress(path, repair=False)}.values())


def passages_stats(path: Path) -> dict:
    records = last_records(path, lambda r: (r["doc_id"], r["field"]))
    done = [r for r in records if r["status"] != "error"]
    by_field: dict[str, Counter] = defaultdict(Counter)
    per_doc_seconds: dict[str, float] = defaultdict(float)
    passages = [p for r in done for p in r["passages"]]
    for r in done:
        seconds = r.get("metrics", {}).get("total_duration", 0) / 1e9
        per_doc_seconds[r["doc_id"]] += seconds
        c = by_field[r["field"]]
        c["fields"] += 1
        c["seconds"] += seconds
        c["passages"] += len(r["passages"])
        c["without_passages"] += not r["passages"]
    sentences = sum(r.get("sentence_count", 0) for r in done)
    selected = sum(len(p["sentence_ids"]) for p in passages)
    contiguous = sum(p["sentence_ids"] == list(range(p["sentence_ids"][0], p["sentence_ids"][-1] + 1)) for p in passages)
    return {
        "fields": len(records), "fields_with_error": len(records) - len(done), "documents": len(per_doc_seconds),
        "model_hours": round(sum(per_doc_seconds.values()) / 3600, 2),
        "model_seconds_per_document": describe(list(per_doc_seconds.values())),
        "calls": sum(len(r.get("model_outputs", [])) for r in done),
        "fields_split_into_chunks": sum(len(r.get("chunks", [])) > 1 for r in done),
        "prompt_tokens": sum(r.get("metrics", {}).get("prompt_eval_count", 0) for r in done),
        "output_tokens": sum(r.get("metrics", {}).get("eval_count", 0) for r in done),
        "passages": len(passages), "characters_per_passage": describe([len(p["text"]) for p in passages]),
        "sentences_per_passage": describe([len(p["sentence_ids"]) for p in passages]),
        "non_contiguous_passages": len(passages) - contiguous,
        "sentence_coverage": round(selected / sentences, 4) if sentences else None,
        "rejected_selections": dict(Counter(re.sub(r"\d+", "N", x["reason"]) for r in done for x in r.get("rejected", []))),
        "by_field": {f: {k: round(v, 1) for k, v in c.items()} for f, c in sorted(by_field.items(), key=lambda i: -i[1]["seconds"])},
    }


def generation_stats(path: Path) -> dict:
    tries = last_records(path, lambda r: (r["doc_id"], r["passage"]))
    ok = [t for t in tries if "error" not in t]
    per_doc: dict[str, float] = defaultdict(float)
    for t in ok:
        per_doc[t["doc_id"]] += t.get("seconds", 0)
    return {"tries": len(ok), "documents": len(per_doc), "model_hours": round(sum(per_doc.values()) / 3600, 2),
            "seconds_per_try": describe([t.get("seconds", 0) for t in ok]),
            "seconds_per_document": describe(list(per_doc.values())),
            "prompt_tokens": describe([t.get("prompt_tokens") or 0 for t in ok]),
            "output_tokens": describe([t.get("output_tokens") or 0 for t in ok])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--passages-progress", type=Path, help="The .progress.jsonl of form_passages.py.")
    parser.add_argument("--generation-progress", type=Path, help="The .progress.jsonl of generate_qa.py.")
    parser.add_argument("--json", type=Path, help="Write every number to this file.")
    args = parser.parse_args()
    if not args.passages_progress and not args.generation_progress:
        parser.error("Give at least one progress file.")
    stats: dict = {"hardware": hardware()}
    if args.passages_progress:
        stats["passage_formation"] = passages_stats(args.passages_progress)
    if args.generation_progress:
        stats["generation"] = generation_stats(args.generation_progress)
    for stage, values in stats.items():
        print(f"\n== {stage} ==")
        for key, value in values.items():
            print(f"  {key}: {value}")
    if args.json:
        args.json.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
