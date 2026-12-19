#!/usr/bin/env python3
"""Sparse search with BM25: does each question retrieve the field and the document its passage came from?

Every text field of the full corpus (before stage 1) is indexed. By default each field is one BM25
document. With --part-tokens, fields are split into the same parts as dense.py: read from its --vectors
folder, or computed again (this needs the embedding model in Ollama, only to count the tokens of
the prefix, and its tokenizer). IDF and the average length are then computed over the parts, and
the field score is the best score of its parts.
Text: lowercase, no accents, no punctuation, no spaCy stopwords of the config language, no stemming.
A field or document with score 0 is not retrieved. Ties are broken by document id and field position.
Any field that contains the passage literally counts as a hit. Only numbers are printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from common import (BM25Index, Config, Fields, SentenceSplitter, SourceFinder, TokenCounter, digest, load_json,
                    load_queries, local_url, log, make_bm25_tokenizer, question_hash, rank_of, report, require_model,
                    split_parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_json", type=Path, help="The full corpus, before stage 1.")
    parser.add_argument("dataset_json", type=Path, help="Dataset from generate_qa.py.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--part-tokens", type=int, help="Split fields into parts of up to N tokens, as dense.py.")
    # The parts are counted with the embedding model of dense.py; any model served by Ollama can replace it.
    parser.add_argument("--model", default="embeddinggemma")
    parser.add_argument("--tokenizer", type=Path, help="The embedding model's SentencePiece tokenizer.model.")
    parser.add_argument("--vectors", type=Path, help="Folder of a finished dense.py run with the same --part-tokens.")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--per-question", type=Path, help="JSONL with the ranks of each question.")
    args = parser.parse_args()

    config = Config(args.config)
    settings = config.section("retrieval")
    tokenize = make_bm25_tokenizer(settings["stopwords_language"])
    fields = Fields(args.corpus_json, config.section("corpus"))
    log(f"Fields: {len(fields.texts):,} in {len(fields.doc_ids):,} documents")
    whole = BM25Index([tokenize(t) for t in fields.texts], args.k1, args.b)

    if args.part_tokens:
        distinct, mapping = fields.distinct()
        if args.vectors:
            meta = load_json(args.vectors / f"fields_parts{args.part_tokens}.json")
            if meta.get("texts") != digest(distinct) or meta.get("done") != len(distinct):
                sys.exit("The dense run in --vectors is incomplete or comes from another corpus.")
            spans = [[tuple(s) for s in parts] for parts in meta["parts"]]
        else:
            url = local_url(args.ollama_url)
            counter = TokenCounter(url, require_model(url, args.model), settings["document_prefix"], args.tokenizer)
            splitter = SentenceSplitter(config.section("sentences").get("abbreviations", []))
            budget = args.part_tokens - counter.overhead
            log("Splitting the fields into parts...")
            spans = [[(0, len(t))] if counter(t) <= budget else split_parts(t, splitter, counter, args.part_tokens,
                                                                              counter.overhead) for t in distinct]
        documents, starts = [], []
        for f, d in enumerate(mapping):
            starts.append(len(documents))
            documents += [(f, s, e) for s, e in spans[d]]
        index = BM25Index((tokenize(fields.texts[f][s:e]) for f, s, e in documents), args.k1, args.b)
        field_starts = np.asarray(starts, dtype=np.int64)
        print(f"parts of up to {args.part_tokens} tokens: {len(documents):,} BM25 documents for {len(fields.texts):,} fields")
    else:
        index, field_starts = whole, None
    finder = SourceFinder(fields, whole, tokenize)

    queries = load_queries(args.dataset_json)
    print(f"k1 = {args.k1} | b = {args.b} | fields: {len(fields.texts):,} | documents: {len(fields.doc_ids):,} | "
          f"vocabulary: {len(index.vocabulary):,} | questions: {len(queries):,}")
    ranks = {"field": [], "field_same_document": [], "document": []}
    records, missing = [], 0
    for doc_id, position, q in queries:
        relevant = finder.find(q["passage"], doc_id)
        missing += not relevant
        own = [d for d in relevant if fields.owner[d] == doc_id]
        scores = index.scores(tokenize(q["question"]))
        if field_starts is not None:
            scores = np.maximum.reduceat(scores, field_starts)
        doc_position = fields.doc_position.get(doc_id)
        ranks["field"].append(rank_of(scores, relevant, True))
        ranks["field_same_document"].append(rank_of(scores, own, True))
        ranks["document"].append(None if doc_position is None else rank_of(fields.doc_scores(scores), [doc_position], True))
        records.append({"doc_id": doc_id, "index": position, "question_hash": question_hash(q["question"]),
                        "part_tokens": args.part_tokens, "copies_in_other_documents": any(fields.owner[d] != doc_id
                                                                                          for d in relevant),
                        "source_field_chars": len(fields.texts[min(own)]) if own else None,
                        **{f"rank_{k}": v[-1] for k, v in ranks.items()}})
    print(f"passage found in no field: {missing:,}")
    report("Document", ranks["document"])
    report("Field (any field that contains the passage)", ranks["field"])
    report("Field of the same document", ranks["field_same_document"])
    if args.per_question:
        with args.per_question.open("w", encoding="utf-8") as out:
            out.writelines(json.dumps(r) + "\n" for r in records)


if __name__ == "__main__":
    main()
