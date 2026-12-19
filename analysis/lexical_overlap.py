#!/usr/bin/env python3
"""How much each question copies the words of its passage.

For each question: the share of the lemmas of its content words found in the passage, and the share
of its pairs of consecutive lemmas found in it; also length, proper nouns and numbers ("anchors")
and loose pronouns. With --squad, the same measure on a SQuAD-format file, where each question is
compared only with the sentence that contains the answer. The spaCy model and the list of loose
pronouns come from the "lexical_overlap" section of the config. Only aggregated numbers are printed.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import GAP, Config, load_json  # noqa: E402

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
BANDS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
LENGTH_BANDS = [(0, 10), (10, 20), (20, 40), (40, None)]


def is_content(token) -> bool:
    return (token.pos_ in CONTENT_POS and not token.is_stop and token.is_alpha) or token.like_num


def is_anchor(token) -> bool:
    return token.pos_ == "PROPN" or token.like_num


def overlap(question: list[str], passage: list[str]) -> tuple[float | None, float | None]:
    if not question:
        return None, None
    words = set(passage)
    unigram = sum(lemma in words for lemma in question) / len(question)
    pairs = list(zip(question, question[1:]))
    if not pairs:
        return unigram, None
    passage_pairs = set(zip(passage, passage[1:]))
    return unigram, sum(pair in passage_pairs for pair in pairs) / len(pairs)


def report(name: str, pairs: list[tuple[str, str]], nlp, loose_references: set[str]) -> None:
    unigrams, bigrams, without_anchors = [], [], []
    anchor_shares, has_anchor, lengths, loose = [], [], [], []
    by_length: dict[tuple, list[float]] = {band: [] for band in LENGTH_BANDS}
    questions = nlp.pipe((q for q, _ in pairs), batch_size=256)
    passages = nlp.pipe((p for _, p in pairs), batch_size=64)
    for q_doc, p_doc in zip(questions, passages):
        content = [t for t in q_doc if is_content(t)]
        q_lemmas = [t.lemma_.lower() for t in content]
        p_lemmas = [t.lemma_.lower() for t in p_doc if is_content(t)]
        unigram, bigram = overlap(q_lemmas, p_lemmas)
        if unigram is not None:
            unigrams.append(unigram)
            anchors = [t for t in content if is_anchor(t)]
            anchor_shares.append(len(anchors) / len(content))
            has_anchor.append(bool(anchors))
            common = [t.lemma_.lower() for t in content if not is_anchor(t)]
            if common:
                words = set(p_lemmas)
                without_anchors.append(sum(lemma in words for lemma in common) / len(common))
            for low, high in LENGTH_BANDS:
                if len(p_lemmas) >= low and (high is None or len(p_lemmas) < high):
                    by_length[(low, high)].append(unigram)
        if bigram is not None:
            bigrams.append(bigram)
        lengths.append(sum(1 for t in q_doc if t.is_alpha))
        loose.append(any(t.lemma_.lower() in loose_references and t.pos_ in {"PRON", "DET"} for t in q_doc))

    print(f"\n=== {name} ===")
    print(f"questions: {len(pairs):,} | with content words: {len(unigrams):,}")
    if not unigrams:
        return
    for label, values in (("words (unigrams)", unigrams), ("word pairs (bigrams)", bigrams)):
        if values:
            print(f"{label}: mean {statistics.mean(values):.1%} | median {statistics.median(values):.1%}")
    print("distribution of the word overlap:")
    for low, high in BANDS:
        print(f"  {low:.0%}-{min(high, 1):.0%}: {sum(low <= v < high for v in unigrams) / len(unigrams):.1%}")
    print(f"questions with every content word in the passage: {sum(v == 1 for v in unigrams) / len(unigrams):.1%}")
    print(f"question length (words): mean {statistics.mean(lengths):.1f} | median {statistics.median(lengths):.0f}")
    print(f"anchors (proper nouns and numbers) among content words: mean {statistics.mean(anchor_shares):.1%}")
    print(f"questions with at least one anchor: {sum(has_anchor) / len(has_anchor):.1%}")
    print(f"questions with a loose pronoun or demonstrative: {sum(loose) / len(loose):.1%}")
    if without_anchors:
        print(f"overlap without anchors: mean {statistics.mean(without_anchors):.1%} | "
              f"median {statistics.median(without_anchors):.1%} (n = {len(without_anchors):,})")
    print("word overlap by passage length (content words):")
    for (low, high), values in by_length.items():
        if values:
            label = f"{low}+" if high is None else f"{low}-{high - 1}"
            print(f"  {label:>6}: mean {statistics.mean(values):.1%} (n = {len(values):,})")


def squad_pairs(path: Path, nlp, sample: int | None, seed: int) -> list[tuple[str, str]]:
    """(question, sentence that contains the answer) for each answerable question."""
    items = [(qa, paragraph["context"]) for article in load_json(path)["data"] for paragraph in article["paragraphs"]
             for qa in paragraph["qas"] if qa.get("answers")]
    if sample and sample < len(items):
        items = random.Random(seed).sample(items, sample)
    pairs = []
    for qa, context in items:
        start = qa["answers"][0]["answer_start"]
        sentence = next((s.text for s in nlp(context).sents if s.start_char <= start < s.end_char), context)
        pairs.append((qa["question"], sentence))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Dataset from generate_qa.py.")
    parser.add_argument("--squad", type=Path, help="A file in the SQuAD format, for comparison.")
    parser.add_argument("--squad-sample", type=int, default=5000, help="SQuAD questions drawn at random.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.dataset and not args.squad:
        parser.error("Give --dataset, --squad or both.")

    settings = Config(args.config).section("lexical_overlap")
    import spacy
    nlp = spacy.load(settings["spacy_model"], disable=["ner"])
    loose_references = set(settings.get("loose_references", []))
    if args.dataset:
        pairs = [(q["question"], q["passage"].replace(GAP, " ")) for qs in load_json(args.dataset).values() for q in qs]
        report(f"dataset ({args.dataset.name})", pairs, nlp, loose_references)
    if args.squad:
        report(f"SQuAD ({args.squad.name}, answer sentence)", squad_pairs(args.squad, nlp, args.squad_sample, args.seed),
               nlp, loose_references)


if __name__ == "__main__":
    main()
