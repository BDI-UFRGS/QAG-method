#!/usr/bin/env python3
"""Stage 1: corpus analysis and preparation.

Reads the corpus with the paths in the "corpus" section of the config and removes the fields that
are of little use for generating questions: fields named in drop_fields, fields whose name contains
a word of drop_fields_containing, fields whose text contains a word of drop_fields_with_words, and
fields with fewer than min_words_per_field words. Fields that are not text are dropped too.

Output: {document id: {field: text}}, in corpus order. A summary of the fields goes to the terminal.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import Config, load_json, log, read_documents, write_json


def drop_reason(name: str, value, settings: dict, content_words: re.Pattern | None) -> str | None:
    if name in settings.get("drop_fields", []):
        return "drop_fields"
    if any(word.lower() in name.lower() for word in settings.get("drop_fields_containing", [])):
        return "drop_fields_containing"
    if not isinstance(value, str) or not value.strip():
        return "not_text_or_empty"
    if content_words and content_words.search(value):
        return "drop_fields_with_words"
    if len(value.split()) < settings.get("min_words_per_field", 0):
        return "min_words_per_field"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    settings = Config(args.config).section("corpus")
    words = settings.get("drop_fields_with_words", [])
    content_words = re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE) if words else None

    documents = read_documents(load_json(args.corpus_json), settings)
    ids = Counter(doc_id for doc_id, _ in documents)
    repeated = [doc_id for doc_id, n in ids.items() if n > 1]
    if repeated:
        sys.exit(f"Repeated document ids ({len(repeated)}), e.g. {repeated[:5]}.")

    kept: dict[str, dict[str, str]] = {}
    removed: Counter = Counter()
    field_words: dict[str, list[int]] = defaultdict(list)
    for doc_id, fields in documents:
        kept[doc_id] = {}
        for name, value in fields.items():
            reason = drop_reason(name, value, settings, content_words)
            if reason:
                removed[(reason, name)] += 1
                continue
            kept[doc_id][name] = value
            field_words[name].append(len(value.split()))

    write_json(args.output, kept)
    log(f"Documents: {len(kept):,} | kept fields: {sum(len(f) for f in kept.values()):,}")
    log("Kept fields (count | median words | max words):")
    for name, counts in sorted(field_words.items()):
        log(f"  {name}: {len(counts):,} | {statistics.median(counts):,.0f} | {max(counts):,}")
    log("Removed fields:")
    for (reason, name), count in sorted(removed.items()):
        log(f"  {reason} | {name}: {count:,}")


if __name__ == "__main__":
    main()
