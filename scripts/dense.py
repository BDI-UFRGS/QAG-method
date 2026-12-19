#!/usr/bin/env python3
"""Dense search: does each question retrieve the field and the document its passage came from?

Every text field of the full corpus (before stage 1) is indexed. Fields longer than --part-tokens
(prefix included) are split into parts of whole sentences; the field score is the best score of its
parts, and the document score is the best score of its fields. Use the model's context window
(2048 for embeddinggemma) as --part-tokens to index whole fields. Any field that contains the
passage literally counts as a hit, including fields of other documents. Scores are the cosine
similarity of the vectors; identical fields get one vector.

Vectors are saved in --vectors and the run resumes where it stopped. --per-question writes the
ranks of each question (no text) for later comparisons. Only numbers are printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from common import (Config, Fields, OllamaUnavailable, RETRY_WAIT_SECONDS, SentenceSplitter, SourceFinder,
                    TokenCounter, BM25Index, digest, http_json, load_queries, local_url, log, make_bm25_tokenizer,
                    question_hash, rank_of, report, require_model, installed_models, split_parts)

TEXTS_PER_SAVE = 256
QUERY_BLOCK = 64
SPLIT_RULE = "v1"  # change it when split_parts changes, so old vectors are not mixed with new ones


class TooLong(Exception):
    pass


def embed(args: argparse.Namespace, texts: list[str], context: int) -> np.ndarray:
    payload = {"model": args.model, "input": texts, "truncate": False, "options": {"num_ctx": context}}
    for attempt in range(6):
        try:
            response = http_json(f"{args.ollama_url}/api/embed", payload, args.timeout)
            break
        except RuntimeError as error:
            if "context" in str(error).lower():
                raise TooLong(str(error)) from error
            if not isinstance(error, OllamaUnavailable) or attempt == 5:
                raise
            log(f"Ollama unavailable ({error}); retrying in {RETRY_WAIT_SECONDS}s")
            time.sleep(RETRY_WAIT_SECONDS)
    vectors = np.asarray(response["embeddings"], dtype=np.float64)
    if vectors.shape[0] != len(texts):
        sys.exit(f"Ollama returned {vectors.shape[0]} vectors for {len(texts)} texts.")
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def embed_all(args, texts: list[str], prefix: str, context: int) -> np.ndarray:
    rows = []
    for start in range(0, len(texts), args.batch):
        try:
            rows.append(embed(args, [prefix + t for t in texts[start:start + args.batch]], context))
        except TooLong:
            sys.exit("Ollama refused a text longer than the context window; check the tokenizer or --part-tokens.")
    return np.vstack(rows)


def field_vectors(args, distinct: list[str], counter: TokenCounter, splitter: SentenceSplitter, identity: dict,
                  prefix: str, context: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectors of every part and the index of the first part of each distinct text (resumable)."""
    folder = args.vectors
    meta_path = folder / f"fields_parts{args.part_tokens}.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {**identity, "done": 0, "files": 0, "parts": []}
    different = [k for k in identity if meta.get(k) != identity[k]]
    if different:
        sys.exit(f"{meta_path} comes from another configuration ({', '.join(different)}); use another --vectors folder.")
    budget = args.part_tokens - counter.overhead
    started, start_done = time.monotonic(), meta["done"]
    stop = len(distinct) if args.limit_fields is None else min(args.limit_fields, len(distinct))
    while meta["done"] < stop:
        batch = distinct[meta["done"]:min(meta["done"] + TEXTS_PER_SAVE, stop)]
        spans = [[(0, len(t))] if counter(t) <= budget else split_parts(t, splitter, counter, args.part_tokens,
                                                                          counter.overhead) for t in batch]
        vectors = embed_all(args, [t[s:e] for t, sp in zip(batch, spans) for s, e in sp], prefix, context)
        np.save(folder / f"fields_parts{args.part_tokens}_{meta['files']:06d}.npy", vectors)
        meta["files"] += 1
        meta["parts"] += [[list(s) for s in sp] for sp in spans]
        meta["done"] += len(batch)
        temporary = meta_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(meta))
        temporary.replace(meta_path)  # "done" only moves after the vectors are on disk
        rate = (meta["done"] - start_done) / (time.monotonic() - started)
        log(f"  fields: {meta['done']:,} of {len(distinct):,} | {rate:.1f}/s | "
            f"~{(len(distinct) - meta['done']) / rate / 3600:.1f} h left")
    if meta["done"] < len(distinct):
        print(f"Test run: {meta['done']:,} of {len(distinct):,} texts have vectors. Run again without --limit-fields.")
        sys.exit(0)
    vectors = np.vstack([np.load(folder / f"fields_parts{args.part_tokens}_{i:06d}.npy") for i in range(meta["files"])])
    starts = np.cumsum([0] + [len(p) for p in meta["parts"]])[:-1]
    split = sum(len(p) > 1 for p in meta["parts"])
    print(f"texts: {len(distinct):,} distinct | split into parts: {split:,} | vectors: {len(vectors):,}")
    return vectors, starts.astype(np.int64)


def query_vectors(args, questions: list[str], prefix: str, context: int, model_digest: str) -> np.ndarray:
    path = args.vectors / f"questions_{hashlib.sha256((model_digest + prefix + digest(questions)).encode()).hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    vectors = embed_all(args, questions, prefix, context)
    np.save(path, vectors)
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path, help="The full corpus, before stage 1.")
    parser.add_argument("dataset_json", type=Path, help="Dataset from generate_qa.py.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True, help="Folder for the vectors.")
    parser.add_argument("--part-tokens", type=int, default=128, help="Maximum part size in tokens, prefix included.")
    # Any embedding model served by Ollama can replace the default (the case study used embeddinggemma); set its
    # prefixes and context window in the "retrieval" section of the config.
    parser.add_argument("--model", default="embeddinggemma")
    parser.add_argument("--tokenizer", type=Path,
                        help="The model's SentencePiece tokenizer.model, to count tokens locally (faster).")
    parser.add_argument("--batch", type=int, default=32, help="Texts per call to Ollama.")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--limit-fields", type=int, help="Embed only the first N texts (time test).")
    parser.add_argument("--per-question", type=Path, help="JSONL with the ranks of each question.")
    args = parser.parse_args()

    config = Config(args.config)
    settings = config.section("retrieval")
    prefix, context = settings["document_prefix"], settings["embedding_context"]
    if not 0 < args.part_tokens <= context:
        parser.error(f"--part-tokens must be between 1 and {context}.")
    args.ollama_url = local_url(args.ollama_url)
    args.model = require_model(args.ollama_url, args.model)
    model_digest = installed_models(args.ollama_url)[args.model]
    counter = TokenCounter(args.ollama_url, args.model, prefix, args.tokenizer, args.timeout)
    if args.tokenizer:
        check = [(counter.ollama_count(s), counter.overhead + counter(s)) for s in settings.get("tokenizer_check_sentences", [])]
        log(f"Tokenizer check (Ollama x local, prefix included): {check}")
        if any(a != b for a, b in check):
            log("WARNING: the local tokenizer does not match Ollama's count; parts may exceed --part-tokens.")
    if args.part_tokens <= counter.overhead:
        parser.error(f"--part-tokens must be larger than the prefix ({counter.overhead} tokens).")
    splitter = SentenceSplitter(config.section("sentences").get("abbreviations", []))
    args.vectors.mkdir(parents=True, exist_ok=True)

    fields = Fields(args.corpus_json, config.section("corpus"))
    distinct, mapping = fields.distinct()
    log(f"Fields: {len(fields.texts):,} in {len(fields.doc_ids):,} documents")
    identity = {"model": args.model, "digest": model_digest, "prefix": prefix, "part_tokens": args.part_tokens,
                "split_rule": SPLIT_RULE, "abbreviations": sorted(splitter.abbreviations), "texts": digest(distinct)}
    parts, part_starts = field_vectors(args, distinct, counter, splitter, identity, prefix, context)

    tokenize = make_bm25_tokenizer(settings["stopwords_language"])
    finder = SourceFinder(fields, BM25Index([tokenize(t) for t in fields.texts], 1.2, 0.75), tokenize)
    queries = load_queries(args.dataset_json)
    relevant = [finder.find(q["passage"], doc_id) for doc_id, _, q in queries]
    own = [[d for d in r if fields.owner[d] == doc_id] for r, (doc_id, _, _) in zip(relevant, queries)]
    mapping_array = np.asarray(mapping, dtype=np.int64)

    print(f"model: {args.model} ({model_digest[:12]}) | parts of up to {args.part_tokens} tokens | "
          f"fields: {len(fields.texts):,} | documents: {len(fields.doc_ids):,} | questions: {len(queries):,}")
    print(f"passage found in no field: {sum(not r for r in relevant):,} | "
          f"passage only in other documents: {sum(bool(r) and not o for r, o in zip(relevant, own)):,}")
    records = [{"doc_id": d, "index": i, "question_hash": question_hash(q["question"]), "part_tokens": args.part_tokens,
                "copies_in_other_documents": any(fields.owner[x] != d for x in r),
                "source_field_chars": len(fields.texts[min(o)]) if o else None}
               for (d, i, q), r, o in zip(queries, relevant, own)]
    questions = [q["question"] for _, _, q in queries]
    for variant, query_prefix in settings["query_prefixes"].items():
        vectors = query_vectors(args, questions, query_prefix, context, model_digest)
        ranks = {"field": [], "field_same_document": [], "document": []}
        for start in range(0, len(queries), QUERY_BLOCK):
            block = np.maximum.reduceat(vectors[start:start + QUERY_BLOCK] @ parts.T, part_starts, axis=1)
            for offset, distinct_scores in enumerate(block):
                i = start + offset
                scores = distinct_scores[mapping_array]
                ranks["field"].append(rank_of(scores, relevant[i], False))
                ranks["field_same_document"].append(rank_of(scores, own[i], False))
                position = fields.doc_position.get(queries[i][0])
                ranks["document"].append(None if position is None else rank_of(fields.doc_scores(scores), [position], False))
        print(f"\n=== query prefix {variant!r}: \"{query_prefix}\" ===")
        report("Document", ranks["document"])
        report("Field (any field that contains the passage)", ranks["field"])
        report("Field of the same document", ranks["field_same_document"])
        for record, f, s, d in zip(records, ranks["field"], ranks["field_same_document"], ranks["document"]):
            record.update({f"rank_field_{variant}": f, f"rank_field_same_document_{variant}": s,
                           f"rank_document_{variant}": d})
    if args.per_question:
        with args.per_question.open("w", encoding="utf-8") as out:
            out.writelines(json.dumps(r) + "\n" for r in records)


if __name__ == "__main__":
    main()
