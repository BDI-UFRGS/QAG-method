#!/usr/bin/env python3
"""Stage 3: generation and validation of question-answer pairs.

For each document, passages are tried from the longest to the shortest, one model call each, until
the document reaches pairs_per_document counted pairs or max_tries tries. Passages that match
skip_passages_matching or start with an infinitive are skipped and do not count as tries. The
model may refuse a passage; otherwise it returns the question, the answer and the evidence.

Validation (patterns in the "validation" section): a pair is discarded when the answer repeats the
question or the question is a near-duplicate of a counted one of the same document. The evidence
is searched in the passage, and warnings flag questions that may break the rules. Flagged pairs
are kept but do not count. The final dataset takes the counted pairs plus the flagged pairs whose
flags are all in included_flags, without the pairs generated from a demonstration's passage.

Progress: one JSON line per try in <output>.progress.jsonl; running again reuses the tries.
Outputs: <output> (dataset {document id: [{question, answer, passage}]}) and <output stem>.full.json
(configuration, summary and every try).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

from common import (Config, chat, fill, load_json, local_url, log, parse_json_object, read_progress, require_model,
                    text_match, write_json)

MAX_OUTPUT_TOKENS = 8192

Ask = Callable[[str], tuple[dict[str, Any], dict[str, Any]]]


class Validator:
    def __init__(self, settings: dict) -> None:
        self.s = settings
        self.word = re.compile(settings["word_pattern"])
        self.stopwords = set(settings["stopwords"])
        self.patterns = {key: re.compile(settings[key]) if settings.get(key) else None
                         for key in ("interrogatives", "text_reference", "document_id", "document_reference",
                                     "internal_label")}

    def stems(self, text: str) -> list[str]:
        """Truncated content words, a crude stemming."""
        return [w[: self.s["stem_length"]] for w in self.word.findall(text.lower())
                if len(w) >= self.s["min_word_length"] and w not in self.stopwords]

    def answer_repeats_question(self, question: str, answer: str) -> bool:
        answer_stems = self.stems(answer)
        if not answer_stems:
            return False
        question_stems = set(self.stems(question))
        return sum(s in question_stems for s in answer_stems) / len(answer_stems) >= self.s["answer_repeat_threshold"]

    def similarity(self, first: str, second: str) -> float:
        a, b = set(self.stems(first)), set(self.stems(second))
        return len(a & b) / len(a | b) if a | b else 0.0

    def found(self, key: str, text: str) -> bool:
        return bool(self.patterns[key] and self.patterns[key].search(text))

    def warnings(self, question: str, answer: str, question_type: str) -> list[str]:
        flags = []
        if not question.strip().endswith("?"):
            flags.append("no_question_mark")
        if self.found("text_reference", question):
            flags.append("text_reference")
        if self.patterns["interrogatives"] and not self.found(
                "interrogatives", " ".join(question.split()[: self.s["interrogative_window"]])):
            flags.append("possible_yes_no")
        if self.found("document_id", question):
            flags.append("cites_document_id")
        if self.found("document_reference", question) and "text_reference" not in flags:
            flags.append("document_reference")
        if self.found("internal_label", question) or self.found("internal_label", answer):
            flags.append("internal_label")
        if not answer.strip():
            flags.append("empty_answer")
        if not question_type:
            flags.append("no_type")
        return flags


def output_schema(keys: dict[str, str], types: list[str]) -> dict[str, Any]:
    names = [keys[k] for k in ("generate", "type", "question", "answer", "evidence", "justification")]
    properties: dict[str, Any] = {name: {"type": "string"} for name in names}
    properties[keys["generate"]] = {"type": "boolean"}
    properties[keys["type"]] = {"type": "string", "enum": types + [""]}
    return {"type": "object", "properties": properties, "required": names, "additionalProperties": False}


def format_demonstrations(demos: dict, keys: dict[str, str], template: str) -> str:
    """Positive then negative demonstrations, each as passage + expected output (the document id is not shown)."""
    blocks = []
    for number, demo in enumerate(demos["positive"] + demos["negative"], start=1):
        output = {keys["generate"]: "question" in demo}
        for key in ("type", "question", "answer", "evidence"):
            output[keys[key]] = demo.get(key, "")
        output[keys["justification"]] = demo["justification"]
        blocks.append(fill(template, number=str(number), passage=demo["passage"],
                           output=json.dumps(output, ensure_ascii=False)))
    return "\n".join(blocks)


def try_passage(doc_id: str, passage: str, ask: Ask, prompt: str, keys: dict, validator: Validator,
                num_ctx: int) -> dict[str, Any]:
    """One try: one model call, then the checks that do not depend on the other pairs."""
    started = time.monotonic()
    parsed, response = ask(prompt)
    result: dict[str, Any] = {"doc_id": doc_id, "passage": passage, "generated": False, "type": "", "question": "",
                              "answer": "", "evidence": "", "evidence_match": None, "flags": []}
    tokens = response.get("prompt_eval_count") or 0
    # Ollama silently cuts prompts longer than num_ctx, so the answer would come from a truncated prompt.
    if tokens + (response.get("eval_count") or 0) >= num_ctx:
        result["discarded_by"] = "context_exceeded"
    elif parsed.get(keys["generate"]) and validator.answer_repeats_question(
            parsed.get(keys["question"], ""), parsed.get(keys["answer"], "")):
        result["discarded_by"] = "answer_repeats_question"
        result["discarded_pair"] = {k: parsed.get(keys[k], "") for k in ("type", "question", "answer")}
    elif parsed.get(keys["generate"]):
        result.update({k: parsed.get(keys[k], "") for k in ("type", "question", "answer", "evidence")})
        result["generated"] = True
        result["evidence_match"] = text_match(result["evidence"], passage) if result["evidence"].strip() else "empty"
        result["flags"] = validator.warnings(result["question"], result["answer"], result["type"])
    if "discarded_by" not in result or result["discarded_by"] == "answer_repeats_question":
        result["justification"] = parsed.get(keys["justification"], "")
    result.update({"seconds": round(time.monotonic() - started, 1), "prompt_tokens": tokens,
                   "output_tokens": response.get("eval_count")})
    return result


def evidence_ok(result: dict) -> bool:
    return result["evidence_match"] in {"exact", "ignoring_spaces"}


def run_document(doc_id: str, passages: list[str], settings: dict, attempt: Callable[[str], dict],
                 validator: Validator, skip: Callable[[str], str | None], seed: int) -> dict[str, Any]:
    order = list(passages)
    random.Random(f"{seed}:{doc_id}").shuffle(order)
    order.sort(key=lambda p: -len(p.split()))  # stable: same-length passages keep the shuffled order
    counted, tries, skipped = [], [], Counter()
    error = None
    for passage in order:
        if len(counted) >= settings["pairs_per_document"] or len(tries) >= settings["max_tries"]:
            break
        reason = skip(passage)
        if reason:
            skipped[reason] += 1
            continue
        try:
            result = dict(attempt(passage), try_number=len(tries) + 1)
        except Exception as exc:  # the document stops here, keeps its earlier tries and is redone on the next run
            error = f"{type(exc).__name__}: {exc}"
            break
        if result["generated"]:
            repeated = next((q for q in counted
                             if validator.similarity(q["question"], result["question"]) >= validator.s["duplicate_threshold"]),
                            None)
            if repeated:
                result.update(generated=False, discarded_by="near_duplicate", repeats=repeated["question"])
            else:
                result["counts"] = evidence_ok(result) and not result["flags"]
                if result["counts"]:
                    counted.append(result)
        tries.append(result)
    return {"doc_id": doc_id, "passages": len(order), "counted": len(counted), "skipped": dict(skipped),
            "error": error, "tries": tries}


def included(result: dict, included_flags: set[str]) -> bool:
    flags = set(result["flags"]) | ({"evidence_not_found"} if not evidence_ok(result) else set())
    return flags <= included_flags


def build_dataset(documents: list[dict], included_flags: set[str], demo_passages: set) -> dict[str, list[dict]]:
    dataset = {}
    for doc in sorted(documents, key=lambda d: d["doc_id"]):
        dataset[doc["doc_id"]] = [{k: t[k] for k in ("question", "answer", "passage")} for t in doc["tries"]
                                  if t["generated"] and included(t, included_flags)
                                  and (doc["doc_id"], t["passage"]) not in demo_passages]
    return dataset


def near_duplicates(dataset: dict[str, list[dict]], validator: Validator) -> list[tuple[float, str, int, int]]:
    """Pairs of questions of the same document at or above the duplicate threshold (flagged pairs were not compared)."""
    pairs = []
    for doc_id, questions in dataset.items():
        for (i, a), (j, b) in combinations(enumerate(questions), 2):
            value = validator.similarity(a["question"], b["question"])
            if value >= validator.s["duplicate_threshold"]:
                pairs.append((value, doc_id, i, j))
    return pairs


def ollama_asker(args: argparse.Namespace, system: str, schema: dict) -> Ask:
    def ask(prompt: str) -> tuple[dict[str, Any], dict[str, Any]]:
        payload = {
            "model": args.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
            "format": schema,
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
        return parse_json_object(content), response
    return ask


def skipper(settings: dict) -> Callable[[str], str | None]:
    patterns = [re.compile(p) for p in settings.get("skip_passages_matching", [])]
    nlp = None
    if settings.get("skip_passages_starting_with_infinitive"):
        import spacy
        nlp = spacy.load(settings["spacy_model"], disable=["ner", "parser"])

    def skip(passage: str) -> str | None:
        if any(p.match(passage) for p in patterns):
            return "pattern"
        if nlp:
            words = [t for t in nlp(passage) if t.is_alpha]
            if words and words[0].pos_ in {"VERB", "AUX"} and "Inf" in words[0].morph.get("VerbForm"):
                return "infinitive"
        return None
    return skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("passages_json", type=Path, help="Output of form_passages.py.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    # Any instruction-following model served by Ollama can replace the default (the case study used gpt-oss:20b).
    parser.add_argument("--model", default="gpt-oss:20b")
    parser.add_argument("--think", choices=["low", "medium", "high", "none"], default="low",
                        help="Reasoning level, for models that support it (gpt-oss); 'none' leaves it out.")
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--sample", type=int, help="Use N documents drawn at random (pilot runs).")
    parser.add_argument("--duplicate-pairs", type=Path, help="Text file with the near-duplicate pairs, for reading.")
    args = parser.parse_args()

    config = Config(args.config)
    settings, validation = config.section("generation"), config.section("validation")
    keys, types = settings["output_keys"], settings["question_types"]
    demos = config.json("generation", "demonstrations")
    system, template = config.text("generation", "system_prompt"), config.text("generation", "user_prompt")
    examples = format_demonstrations(demos, keys, settings["demonstration_template"])
    schema = output_schema(keys, types)
    validator = Validator(validation)

    passages: dict[str, list[str]] = load_json(args.passages_json)
    doc_ids = list(passages)
    if args.sample:
        if not 0 < args.sample <= len(doc_ids):
            parser.error(f"--sample must be between 1 and the number of documents ({len(doc_ids):,}).")
        chosen = set(random.Random(args.seed).sample(doc_ids, args.sample))
        doc_ids = [d for d in doc_ids if d in chosen]

    # included_flags only chooses the pairs of the final dataset, so changing it reuses every try.
    rules = {k: v for k, v in validation.items() if k != "included_flags"}
    fingerprint = hashlib.sha256(json.dumps([args.model, args.think, args.num_ctx, args.seed, system, template, examples,
                                             schema, rules], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    progress_path = args.output.with_name(args.output.name + ".progress.jsonl")
    done: dict[tuple[str, str], dict] = {}
    for record in read_progress(progress_path):
        if record.get("config") == fingerprint:
            done[(record["doc_id"], record["passage"])] = record
    log(f"Documents: {len(doc_ids):,} | tries already done: {len(done):,}")

    ask = None
    skip = skipper(settings)
    documents = []
    with progress_path.open("a", encoding="utf-8") as progress:
        for number, doc_id in enumerate(doc_ids, start=1):
            def attempt(passage: str) -> dict:
                nonlocal ask
                key = (doc_id, passage)
                if key not in done:
                    if ask is None:
                        args.ollama_url = local_url(args.ollama_url)
                        args.model = require_model(args.ollama_url, args.model)
                        ask = ollama_asker(args, system, schema)
                    prompt = fill(template, examples=examples, passage=passage)
                    done[key] = try_passage(doc_id, passage, ask, prompt, keys, validator, args.num_ctx)
                    progress.write(json.dumps({**done[key], "config": fingerprint}, ensure_ascii=False) + "\n")
                    progress.flush()
                return {k: v for k, v in done[key].items() if k != "config"}
            doc = run_document(doc_id, passages[doc_id], settings, attempt, validator, skip, args.seed)
            documents.append(doc)
            status = f"ERROR after {len(doc['tries'])} tries: {doc['error']}" if doc["error"] else \
                f"{doc['counted']} counted pair(s) in {len(doc['tries'])} tries"
            log(f"[{number}/{len(doc_ids)}] {doc_id}: {status}")
    errors = sum(1 for d in documents if d["error"])

    demo_passages = {(d.get("doc_id"), d["passage"]) for d in demos["positive"] + demos["negative"]}
    dataset = build_dataset(documents, set(validation["included_flags"]), demo_passages)
    duplicates = near_duplicates(dataset, validator)
    tries = [t for d in documents for t in d["tries"]]
    generated = [t for t in tries if t["generated"]]
    summary = {
        "documents": len(documents),
        "documents_with_error": errors,
        "documents_by_counted_pairs": dict(sorted(Counter(d["counted"] for d in documents if not d["error"]).items())),
        "tries": len(tries),
        "generated": len(generated),
        "counted": sum(1 for t in generated if t.get("counts")),
        "evidence_found": sum(1 for t in generated if evidence_ok(t)),
        "flags": dict(Counter(f for t in generated for f in t["flags"])),
        "no_pair": dict(Counter(t.get("discarded_by", "model_refused") for t in tries if not t["generated"])),
        "skipped": dict(sum((Counter(d["skipped"]) for d in documents), Counter())),
        "largest_prompt_tokens": max((t.get("prompt_tokens") or 0 for t in tries), default=0),
        "dataset_pairs": sum(len(q) for q in dataset.values()),
        "dataset_documents_with_pairs": sum(1 for q in dataset.values() if q),
        "near_duplicate_pairs": len(duplicates),
    }
    write_json(args.output.with_name(args.output.stem + ".full.json"),
               {"config": {"model": args.model, "think": args.think, "num_ctx": args.num_ctx, "seed": args.seed,
                           "fingerprint": fingerprint}, "summary": summary, "documents": documents})
    write_json(args.output, dataset)
    if args.duplicate_pairs:
        with args.duplicate_pairs.open("w", encoding="utf-8") as out:
            for value, doc_id, i, j in sorted(duplicates, reverse=True):
                a, b = dataset[doc_id][i], dataset[doc_id][j]
                out.write(f"=== {doc_id} | {i} and {j} | similarity {value:.2f}\n{a['question']}\n{b['question']}\n\n")
    for key, value in summary.items():
        log(f"  {key}: {value}")
    if errors:
        log(f"{errors} document(s) stopped with an error and keep only the tries made before it (see the "
            f"\"error\" field in {args.output.stem}.full.json). Run again to redo them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
