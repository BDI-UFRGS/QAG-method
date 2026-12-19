#!/usr/bin/env python3
"""Stage 2: passage formation.

Each field goes whole to a local LLM, with its sentences numbered; the model returns only the
numbers of the sentences of each passage, and the passages are rebuilt from the original text.
Only fields too long for the context window are split into chunks of whole sentences that overlap.
When two passages share a sentence, the longer one is kept. At the end, a rule-based filter
removes short passages that only announce an action (settings in the "passage_filter" section).

Progress is saved after each field in <output>.progress.jsonl; running the same command again
reuses the finished fields and retries the failed ones.

Output: {document id: [passage, ...]}. Removed passages go to <output stem>.removed.json
(passages.removed.json for --output passages.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from common import (GAP, Config, SentenceSplitter, chat, fill, load_json, local_url, log, parse_json_object,
                    read_progress, require_model, text_match, write_json)

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "passages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"sentence_ids": {"type": "array", "items": {"type": "integer"}}},
                "required": ["sentence_ids"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["passages"],
    "additionalProperties": False,
}
MAX_OUTPUT_TOKENS = 8192  # an answer that reaches it is treated as a runaway repetition
FILTER_TESTS = ("infinitive", "noun", "future")

Ask = Callable[[str], tuple[dict[str, Any], str]]


# ---------------------------------------------------------------- selection by the model


def display(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_prompt(template: str, demonstrations: str, field_name: str, sentences: list[dict]) -> str:
    numbered = "\n".join(f"[{s['id']}] {display(s['text'])}" for s in sentences)
    return fill(template, examples=demonstrations, field_name=field_name, numbered_sentences=numbered)


def make_chunks(sentences: list[dict], max_chars: int, overlap_chars: int) -> list[list[int]]:
    """Sentence indexes of each chunk; a chunk starts with whole sentences of the previous one."""
    sizes = [len(display(s["text"])) + 8 for s in sentences]
    if sum(sizes) <= max_chars:
        return [list(range(len(sentences)))]
    chunks, start = [], 0
    while start < len(sentences):
        end, total = start, 0
        while end < len(sentences) and (end == start or total + sizes[end] <= max_chars):
            total += sizes[end]
            end += 1
        chunks.append(list(range(start, end)))
        if end >= len(sentences):
            break
        next_start, overlap = end, 0
        while next_start > start + 1 and overlap < overlap_chars:
            next_start -= 1
            overlap += sizes[next_start]
        start = next_start if next_start > start else end
    return chunks


def rebuild(candidates: list[list], sentences: list[dict], text: str) -> tuple[list[dict], list[dict]]:
    """Valid, non-overlapping passages (longer wins) rebuilt from the original text, and the rejected selections."""
    valid, rejected = [], []
    for ids in candidates:
        if not ids or any(isinstance(v, bool) or not isinstance(v, int) for v in ids):
            rejected.append({"sentence_ids": ids, "reason": "IDs must be integers."})
            continue
        unique = sorted(set(ids))
        if unique[0] < 1 or unique[-1] > len(sentences):
            rejected.append({"sentence_ids": ids, "reason": "ID outside field range."})
            continue
        valid.append(unique)
    valid.sort(key=lambda ids: (-len(ids), ids[0]))
    used: set[int] = set()
    accepted = []
    for ids in valid:
        if used.intersection(ids):
            rejected.append({"sentence_ids": ids, "reason": "Overlaps a longer accepted passage."})
            continue
        accepted.append(ids)
        used.update(ids)
    passages = []
    for ids in sorted(accepted, key=lambda ids: ids[0]):
        if ids == list(range(ids[0], ids[-1] + 1)):
            passage = text[sentences[ids[0] - 1]["start_char"] : sentences[ids[-1] - 1]["end_char"]]
        else:
            passage = GAP.join(sentences[i - 1]["text"] for i in ids)
        passages.append({"sentence_ids": ids, "text": passage})
    return passages, rejected


def select_field(field_name: str, text: str, ask: Ask, prompts: dict[str, str], splitter: SentenceSplitter,
                 args: argparse.Namespace) -> dict[str, Any]:
    sentences = splitter.spans(text)
    if not sentences:
        return {"status": "no_passages", "passages": [], "rejected": []}
    chunks = make_chunks(sentences, args.chunk_chars, args.overlap_chars)
    candidates: dict[tuple, list] = {}
    rejected: list[dict] = []
    outputs, metrics = [], Counter()
    for number, chunk in enumerate(chunks, start=1):
        part = [sentences[i] for i in chunk]
        first, last = part[0]["id"], part[-1]["id"]
        prompt = build_prompt(prompts["user"], prompts["demonstrations"], field_name, part)
        # Bytes bound the token count; Ollama would silently cut a longer prompt.
        bound = len((prompts["system"] + "\n" + prompt).encode("utf-8")) + 512
        if bound > args.num_ctx:
            raise ValueError(f"Chunk {number} may exceed the context window ({bound} > {args.num_ctx}); "
                             "lower --chunk-chars or raise --num-ctx.")
        response, raw = ask(prompt)
        parsed = parse_json_object(raw)
        outputs.append({"chunk": number, "sentence_range": [first, last], "output": parsed})
        for key in ("total_duration", "prompt_eval_count", "eval_count"):
            if isinstance(response.get(key), int):
                metrics[key] += response[key]
        if not isinstance(parsed.get("passages"), list):
            raise ValueError("The output must contain a `passages` list.")
        for item in parsed["passages"]:
            ids = item.get("sentence_ids") if isinstance(item, dict) else item
            ids = ids if isinstance(ids, list) else []
            if not all(isinstance(i, int) and not isinstance(i, bool) and first <= i <= last for i in ids):
                rejected.append({"sentence_ids": ids, "reason": f"ID outside chunk {number} range."})
                continue
            candidates.setdefault(tuple(sorted(set(ids))), ids)  # same passage found in two chunks
    passages, invalid = rebuild(list(candidates.values()), sentences, text)
    return {"status": "selected" if passages else "no_passages", "passages": passages, "rejected": rejected + invalid,
            "sentence_count": len(sentences), "chunks": [[sentences[c[0]]["id"], sentences[c[-1]]["id"]] for c in chunks],
            "model_outputs": outputs, "metrics": dict(metrics)}


def ollama_asker(args: argparse.Namespace, system: str) -> Ask:
    def ask(prompt: str) -> tuple[dict[str, Any], str]:
        payload = {
            "model": args.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "format": OUTPUT_SCHEMA,
            "keep_alive": "10m",
            "options": {"temperature": 0, "seed": args.seed, "num_ctx": args.num_ctx, "num_predict": MAX_OUTPUT_TOKENS},
        }
        if args.think != "none":
            payload["think"] = args.think
        response = chat(args.ollama_url, payload, args.timeout)
        if response.get("done_reason") == "length":
            raise RuntimeError(f"Model output hit the {MAX_OUTPUT_TOKENS}-token cap (runaway answer).")
        content = response.get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Ollama returned an empty message.")
        return response, content.strip()
    return ask


# ---------------------------------------------------------------- passage filter


def word_count(text: str) -> int:
    return sum(1 for word in text.split() if word != GAP.strip())


def is_future(token) -> bool:
    return "Fut" in token.morph.get("Tense")


def passage_type(doc, tests: list[str]) -> str | None:
    words = [token for token in doc if token.is_alpha]
    if not words:
        return None
    first = words[0]
    if "infinitive" in tests and first.pos_ in {"VERB", "AUX"} and "Inf" in first.morph.get("VerbForm"):
        return "infinitive"
    finite = any(t.pos_ in {"VERB", "AUX"} and "Fin" in t.morph.get("VerbForm") for t in doc)
    # A capitalized common noun is often tagged as a proper noun.
    if "noun" in tests and first.pos_ in {"NOUN", "PROPN"} and not finite:
        return "noun"
    if "future" in tests:
        root = next(iter(doc.sents)).root
        if is_future(root) or any(c.dep_.startswith("aux") and is_future(c) for c in root.children):
            return "future"
    return None


def filter_passages(passages: dict[str, list[str]], settings: dict) -> tuple[dict[str, list[str]], list[dict]]:
    import spacy  # the parser finds the main verb of the first sentence (future test)
    nlp = spacy.load(settings["spacy_model"], disable=["ner"])
    tests = settings.get("tests", list(FILTER_TESTS))
    markers = settings.get("justification_markers", [])
    marker = re.compile(r"\b(?:" + "|".join(map(re.escape, markers)) + r")\b", re.IGNORECASE) if markers else None
    max_words, max_future = settings["max_words"], settings.get("max_words_future", settings["max_words"])
    short = sorted({t for texts in passages.values() for t in texts if word_count(t) <= max(max_words, max_future)})
    log(f"Filter: checking {len(short):,} short passages with spaCy...")
    removable: dict[str, str] = {}
    for text, doc in zip(short, nlp.pipe(short, batch_size=256)):
        kind = passage_type(doc, tests)
        if not kind or (marker and marker.search(text)):
            continue
        if word_count(text) <= (max_future if kind == "future" else max_words):
            removable[text] = kind
    kept, removed = {}, []
    for doc_id, texts in passages.items():
        kept[doc_id] = [t for t in texts if t not in removable]
        removed += [{"doc_id": doc_id, "passage": t, "type": removable[t], "words": word_count(t)}
                    for t in texts if t in removable]
    return kept, removed


# ---------------------------------------------------------------- run


def load_progress(path: Path, fingerprint: str) -> dict[tuple[str, str], dict]:
    return {(r["doc_id"], r["field"]): r for r in read_progress(path)
            if r.get("config") == fingerprint and r["status"] != "error"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path, help="Output of prepare_corpus.py.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    # Any instruction-following model served by Ollama can replace the default (the case study used gpt-oss:20b).
    parser.add_argument("--model", default="gpt-oss:20b")
    parser.add_argument("--think", choices=["low", "medium", "high", "none"], default="low",
                        help="Reasoning level, for models that support it (gpt-oss); 'none' leaves it out.")
    parser.add_argument("--num-ctx", type=int, default=32768)
    parser.add_argument("--chunk-chars", type=int, default=20000, help="Maximum characters per chunk of a long field.")
    parser.add_argument("--overlap-chars", type=int, default=2000, help="Minimum characters repeated between chunks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--limit", type=int, help="Process only the first N documents (test).")
    args = parser.parse_args()

    config = Config(args.config)
    selection = config.section("selection")
    prompts = {"system": config.text("selection", "system_prompt"), "user": config.text("selection", "user_prompt"),
               "demonstrations": config.text("selection", "demonstrations")}
    splitter = SentenceSplitter(config.section("sentences").get("abbreviations", []))
    corpus: dict[str, dict[str, str]] = load_json(args.corpus_json)
    documents = list(corpus.items())[: args.limit] if args.limit else list(corpus.items())

    fingerprint = hashlib.sha256(json.dumps(
        [args.model, args.think, args.num_ctx, args.seed, prompts, selection, config.section("sentences")],
        ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    progress_path = args.output.with_name(args.output.name + ".progress.jsonl")
    done = load_progress(progress_path, fingerprint)
    todo = [(d, f) for d, fields in documents for f in fields if (d, f) not in done]
    log(f"Documents: {len(documents):,} | fields: {sum(len(f) for _, f in documents):,} | "
        f"already done: {sum(len(f) for _, f in documents) - len(todo):,}")

    if todo:
        args.ollama_url = local_url(args.ollama_url)
        args.model = require_model(args.ollama_url, args.model)
        ask = ollama_asker(args, prompts["system"])
        started = time.monotonic()
        with progress_path.open("a", encoding="utf-8") as progress:
            for number, (doc_id, field) in enumerate(todo, start=1):
                try:
                    result = select_field(field, corpus[doc_id][field], ask, prompts, splitter, args)
                except Exception as error:  # recorded; retried on the next run
                    result = {"status": "error", "error": f"{type(error).__name__}: {error}", "passages": []}
                result.update({"doc_id": doc_id, "field": field, "config": fingerprint, "chunk_chars": args.chunk_chars})
                progress.write(json.dumps(result, ensure_ascii=False) + "\n")
                progress.flush()
                if result["status"] != "error":
                    done[(doc_id, field)] = result
                elapsed = time.monotonic() - started
                log(f"[{number}/{len(todo)}] {doc_id} | {field}: {result['status']}, {len(result['passages'])} passage(s)"
                    f" | ETA {(elapsed / number * (len(todo) - number)) / 3600:.1f} h")

    failed = [(d, f) for d, fields in documents for f in fields if (d, f) not in done]
    if failed:
        log(f"{len(failed):,} field(s) failed (see the progress file). Run again to retry them; for runaway "
            "outputs, a smaller --chunk-chars helps (the case study used 10000).")
        sys.exit(1)

    passages: dict[str, list[str]] = {}
    checks, rejected = Counter(), Counter()
    for doc_id, fields in documents:
        passages[doc_id] = []
        for field, text in fields.items():
            record = done[(doc_id, field)]
            ids = [i for p in record["passages"] for i in p["sentence_ids"]]
            checks["sentence_in_two_passages"] += len(ids) - len(set(ids))
            for p in record["passages"]:
                checks[text_match(p["text"], text)] += 1
                passages[doc_id].append(p["text"])
            rejected.update(r["reason"] for r in record.get("rejected", []))
    kept, removed = filter_passages(passages, config.section("passage_filter"))
    write_json(args.output.with_name(args.output.stem + ".removed.json"), removed)
    write_json(args.output, kept)

    total = sum(len(t) for t in passages.values())
    log(f"Passages: {total:,} | removed by the filter: {len(removed):,} | kept: {total - len(removed):,}")
    log(f"Removed by type: {dict(Counter(r['type'] for r in removed))}")
    log(f"Checks: {dict(checks)} | rejected selections: {dict(rejected)}")
    log(f"Documents without passages: {sum(1 for t in kept.values() if not t):,}")


if __name__ == "__main__":
    main()
