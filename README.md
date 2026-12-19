# QAG method

A method to generate question–answer (QA) pairs from a domain-specific, internal-use document base, running every model locally. Each pair keeps the document and the passage it came from, so the dataset can be used to evaluate retrieval and retrieval-augmented generation (RAG) systems over that base.

The method was proposed and evaluated in the undergraduate final project (TCC) cited below, with the Quaesta system as case study: 7,840 research project proposals of Embrapa, in Brazilian Portuguese. This repository is the generic version of that code. The method is the same; everything that depends on the document base is in a configuration folder (`configs/quaesta/` holds the one used in the TCC).

No document text leaves the machine: the scripts only talk to an [Ollama](https://ollama.com) server on `localhost`.

## Stages

| Stage (TCC section) | Script | Input → output |
|---|---|---|
| 1. Corpus preparation (5.1) | `scripts/prepare_corpus.py` | corpus → `{document id: {field: text}}`, without the fields of little use for generation |
| 2. Passage formation (5.2) | `scripts/form_passages.py` | prepared corpus → `{document id: [passage, ...]}` |
| 3. Generation and validation (5.3, 5.4) | `scripts/generate_qa.py` | passages → dataset `{document id: [{question, answer, passage}]}` |
| Evaluation: LLM judge (5.5.2) | `scripts/judge.py` | sample of pairs → ratings per criterion |
| Evaluation: retrieval (5.5.5) | `scripts/bm25.py`, `scripts/dense.py` | full corpus + dataset → Hit@k, MRR@10 and median rank of the source field and document |

`scripts/common.py` holds the code shared by the scripts. The `analysis/` folder has the analyses used in the TCC:

- `agreement.py`: agreement between raters (5.5.4);
- `lexical_overlap.py`: how much the questions copy the words of the passage (5.5.3);
- `run_stats.py`: run time, calls and tokens of stages 2 and 3;
- `compare_retrieval.py`: two retrieval runs compared question by question.

### What each stage does

1. **Preparation.** Removes the fields listed in the configuration: by exact name, by a word in the name (e.g. every field with "title"), by a word in the text, and fields shorter than a number of words.
2. **Passage formation.** Each field goes whole to the LLM with its sentences numbered. The model answers only with sentence numbers, and the passages are rebuilt from the original text, so every passage is literal. Only fields longer than the context window are split, into overlapping chunks of whole sentences. A rule-based filter then removes short passages that only announce an action ("Evaluate the yield."), unless they have a justification marker ("in order to", "because").
3. **Generation and validation.** For each document, passages are tried from the longest to the shortest until it has the target number of pairs or reaches the try limit. The model may refuse a passage. Pairs are discarded when the answer repeats the question or the question is a near-duplicate of one already accepted. Other checks only flag the pair: evidence not found in the passage, references to "the text" or "the document", internal labels, and so on. The final dataset keeps the pairs whose flags are all in `included_flags`.

## Requirements

- Python 3.11 (the TCC used 3.11).
- `pip install -r requirements.txt`, then the spaCy model of the corpus language (`python -m spacy download pt_core_news_md`). The TCC used spaCy 3.8.16 and `pt_core_news_md` 3.8.0.
- Ollama, with the models you choose. The TCC used `ollama pull gpt-oss:20b` (stages 2 and 3), `ollama pull qwen3:14b` (judge) and `ollama pull embeddinggemma` (dense search).
- Dense search, optional but much faster: the model's `tokenizer.model` (for embeddinggemma, from [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)), to count tokens locally.

Any model served by Ollama can replace the defaults, with `--model`. Each script states this next to the option.

## Usage

The commands use the TCC configuration. Every script prints its progress to the terminal. Stages 2 and 3, the judge and the dense search save their progress, so running the same command again continues where it stopped.

```bash
CONFIG=configs/quaesta/config.json

# 1. Preparation
python scripts/prepare_corpus.py corpus.json --config $CONFIG --output corpus_prepared.json

# 2. Passage formation (and filter)
python scripts/form_passages.py corpus_prepared.json --config $CONFIG --output passages.json

# 3. Generation and validation
python scripts/generate_qa.py passages.json --config $CONFIG --output dataset.json --duplicate-pairs duplicates.txt

# Evaluation: LLM judge on a sample {"items": [{"id", "passage", "question", "answer"}]}
# (reasoning mode on by default; add --no-think for a model without one)
python scripts/judge.py sample.json --config $CONFIG --output judge.json

# Evaluation: retrieval of the source field and document, on the full corpus (before stage 1)
python scripts/bm25.py corpus.json dataset.json --config $CONFIG --per-question bm25.jsonl
python scripts/dense.py corpus.json dataset.json --config $CONFIG --vectors vectors/ \
    --tokenizer embeddinggemma/tokenizer.model --part-tokens 128 --per-question dense128.jsonl
python scripts/bm25.py corpus.json dataset.json --config $CONFIG --part-tokens 128 --vectors vectors/ \
    --per-question bm25_128.jsonl

# Analyses
python analysis/agreement.py expert.json annotator2.json judge.json --config $CONFIG
python analysis/lexical_overlap.py --config $CONFIG --dataset dataset.json
python analysis/run_stats.py --passages-progress passages.json.progress.jsonl \
    --generation-progress dataset.json.progress.jsonl
python analysis/compare_retrieval.py bm25.jsonl rank_field dense128.jsonl rank_field_search
```

`--part-tokens` sets the size of the search unit in tokens, prefix included. Use the model's context window (2048 for embeddinggemma) for whole fields. The evaluation scripts print only numbers and ids, never document text.

### Input formats

- **Corpus:** a JSON object `{key: record}`. `corpus.id_field` is the dotted path to the document id in the record; if it is missing, the key without `.json` is used. `corpus.fields_key` is the dotted path to the object with the text fields; if it is empty, the record itself is used.
- **Ratings** (`analysis/agreement.py`): `{"annotator": name, "ratings": [{"id", <criterion>: <level>, ...}]}`. `judge.py` writes the same shape.

## Configuration

One folder per document base. `config.json` points to the other files, with paths relative to it.

| Section | What it holds |
|---|---|
| `corpus` | id and fields paths; fields to remove (`drop_fields`, `drop_fields_containing`, `drop_fields_with_words`, `min_words_per_field`) |
| `sentences` | abbreviations that do not end a sentence |
| `selection` | prompts and demonstrations of passage formation |
| `passage_filter` | spaCy model, word limits, the tests (`infinitive`, `noun`, `future`) and the justification markers |
| `generation` | prompts, demonstrations, output keys and question types of the prompt, pairs per document, try limit, passages to skip |
| `validation` | the patterns and thresholds of the checks, and `included_flags` |
| `judge` | prompts, criteria and levels (best first) |
| `retrieval` | stopword language of BM25, embedding prefixes and context window |
| `lexical_overlap` | spaCy model and loose pronouns |

### Applying the method to another document base

As described in TCC section 5.6, copy `configs/quaesta/` and change what depends on the documents:

1. the id path, the fields path and the fields of little use for generation;
2. the demonstrations, taken from the new documents (or of the same genre and domain), with positive and negative examples;
3. the instructions of the prompts, the filter rules (they depend on the genre of the texts) and the patterns of the checks: internal labels, references to the document and, if any, the id format;
4. the pairs per document, the try limit and the near-duplicate threshold, tuned in pilot runs on a small sample (`generate_qa.py --sample N`);
5. the reading of the flagged pairs that defines `included_flags`, which must be redone for the new base.

Start with the lowest reasoning level when the model has one (`--think low`). Human evaluation needs raters who know the domain.

## Reproducibility

With the TCC configuration, the scripts follow the procedure of the TCC. Outputs may still differ: temperature 0 and a fixed seed do not guarantee the same output across runs, and other versions of Ollama or of the models may change it.

## Citation

STEFAINSKI, Giulia Chimini. **Método para geração local de pares de pergunta e resposta do domínio agropecuário com LLMs**. Undergraduate final project (Bachelor in Computer Science) – Instituto de Informática, Universidade Federal do Rio Grande do Sul, Porto Alegre, 2026.

## License

MIT (see `LICENSE`).
