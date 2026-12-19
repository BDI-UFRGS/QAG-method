"""Helpers shared by the stage scripts: configuration, files, sentence splitting and the local Ollama client."""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

RETRY_WAIT_SECONDS = 10
GAP = " [...] "  # joins non-adjacent sentences of one passage


# ---------------------------------------------------------------- files and configuration


def log(message: str) -> None:
    text = message.lstrip("\n")
    print(f"{message[: len(message) - len(text)]}[{datetime.now():%H:%M:%S}] {text}", file=sys.stderr, flush=True)


def load_json(path: Path) -> Any:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def read_progress(path: Path, repair: bool = True) -> list[dict]:
    """Records of a .progress.jsonl file. A last line cut by a killed process is ignored and, with repair,
    removed from the file, so the next record starts on a new line."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        try:
            json.loads(data[cut:])
            complete = True
        except ValueError:
            complete = False
            log(f"{path.name}: ignored a cut last line")
            data = data[:cut]
        if repair:
            with path.open("r+b") as file:
                if complete:
                    file.seek(0, 2)
                    file.write(b"\n")
                else:
                    file.truncate(cut)
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def write_json(path: Path, data: Any) -> None:
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(path)


class Config:
    """The corpus configuration (config.json); file paths in it are relative to its folder."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.data = load_json(self.path)

    def section(self, name: str) -> dict[str, Any]:
        if name not in self.data:
            sys.exit(f"{self.path}: missing section {name!r}.")
        return self.data[name]

    def text(self, section: str, key: str) -> str:
        return (self.path.parent / self.section(section)[key]).read_text(encoding="utf-8")

    def json(self, section: str, key: str) -> Any:
        return load_json(self.path.parent / self.section(section)[key])


def fill(template: str, **values: str) -> str:
    """Replace {name} placeholders in one pass; other braces (JSON examples) stay as they are."""
    pattern = re.compile(r"\{(" + "|".join(map(re.escape, values)) + r")\}")
    return pattern.sub(lambda match: values[match.group(1)], template)


# ---------------------------------------------------------------- corpus


def get_path(record: dict, dotted: str) -> Any:
    value: Any = record
    for key in dotted.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    return value


def document_id(key: str, record: dict, id_field: str | None) -> str:
    """The value at id_field (first item if it is a list); otherwise the corpus key without ".json"."""
    value = get_path(record, id_field) if id_field else None
    if isinstance(value, list):
        value = value[0] if value else None
    return str(value) if value not in (None, "") else key.removesuffix(".json")


def read_documents(corpus: dict, corpus_config: dict) -> list[tuple[str, dict]]:
    """(document id, {field: value}) in corpus order."""
    fields_key = corpus_config.get("fields_key")
    result = []
    for key, record in corpus.items():
        fields = get_path(record, fields_key) if fields_key else record
        result.append((document_id(key, record, corpus_config.get("id_field")), fields if isinstance(fields, dict) else {}))
    return result


# ---------------------------------------------------------------- sentences and passages


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


class SentenceSplitter:
    """Regex sentence splitter that keeps exact character offsets; abbreviations come from the config."""

    BOUNDARY = re.compile(r"[.!?]+(?:[\"”’\)\]]*)?(?=\s+|$)")
    SECTION_NUMBER = re.compile(r"\d+(?:\.\d+)*\.")

    def __init__(self, abbreviations: list[str]) -> None:
        self.abbreviations = {a.lower() for a in abbreviations}

    def is_abbreviation(self, candidate: str) -> bool:
        last = re.search(r"([^\s]+)$", candidate.rstrip().lower())
        if not last:
            return False
        token = last.group(1).strip('"“”()[]{}')
        return token in self.abbreviations or bool(re.fullmatch(r"(?:[a-záàâãéêíóôõúç]\.){2,}", token))

    def spans(self, text: str) -> list[dict[str, Any]]:
        spans: list[dict[str, Any]] = []
        start = 0

        def add(begin: int, end: int) -> None:
            begin, end = trim_span(text, begin, end)
            if begin < end:
                spans.append({"id": len(spans) + 1, "start_char": begin, "end_char": end, "text": text[begin:end]})

        for match in self.BOUNDARY.finditer(text):
            end = match.end()
            candidate = text[start:end]
            if match.group(0).startswith(".") and self.is_abbreviation(candidate):
                continue
            if self.SECTION_NUMBER.fullmatch(candidate.strip()):
                continue
            add(start, end)
            start = end
        add(start, len(text))
        return spans


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parts_in_order(parts: list[str], source: str) -> bool:
    position = 0
    for part in parts:
        found = source.find(part, position)
        if found == -1:
            return False
        position = found + len(part)
    return True


def text_match(text: str, source: str) -> str:
    """'exact', 'ignoring_spaces' or 'not_found'. Parts joined by GAP must appear in order."""
    if text in source:
        return "exact"
    parts = text.split(GAP)
    if len(parts) > 1 and parts_in_order(parts, source):
        return "exact"
    if parts_in_order([squash(part) for part in parts], squash(source)):
        return "ignoring_spaces"
    return "not_found"


# ---------------------------------------------------------------- Ollama (local only)


class OllamaUnavailable(RuntimeError):
    """Connection or server failure; worth retrying."""


class OllamaServerError(OllamaUnavailable):
    """HTTP 5xx from Ollama (e.g. out of memory); retried only a few times."""


class OllamaTimeout(RuntimeError):
    """No answer in time; retrying would repeat it."""


def local_url(url: str) -> str:
    """Refuse any address other than this machine, so no text of the corpus leaves it."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        sys.exit("The Ollama URL must point to localhost (http://127.0.0.1:11434).")
    return url.rstrip("/")


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 600) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise (OllamaServerError if error.code >= 500 else RuntimeError)(f"Ollama HTTP {error.code}: {body}") from error
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise OllamaTimeout(f"No answer within {timeout}s.") from error
        raise OllamaUnavailable("Could not connect to Ollama. Start it with `ollama serve`.") from error
    except TimeoutError as error:
        raise OllamaTimeout(f"No answer within {timeout}s.") from error
    except ConnectionError as error:
        raise OllamaUnavailable(f"Ollama connection failed: {error}") from error


def installed_models(url: str, timeout: int = 30) -> dict[str, str]:
    """{model name: digest} of the models installed in Ollama."""
    return {m["name"]: m.get("digest", "?") for m in http_json(f"{url}/api/tags", timeout=timeout).get("models", [])}


def require_model(url: str, model: str) -> str:
    """The installed name of the model (adds ":latest" when needed), or exit."""
    models = installed_models(url)
    for name in (model, f"{model}:latest"):
        if name in models:
            return name
    sys.exit(f"Model {model!r} is not installed. Run: ollama pull {model}")


SERVER_ERROR_RETRIES = 5


def chat(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    """POST /api/chat. A lost connection is retried every RETRY_WAIT_SECONDS until Ollama is back;
    a server error (HTTP 5xx) only SERVER_ERROR_RETRIES times, then it is raised."""
    attempt, server_errors = 1, 0
    while True:
        try:
            return http_json(f"{url}/api/chat", payload=payload, timeout=timeout)
        except OllamaUnavailable as error:
            if isinstance(error, OllamaServerError):
                server_errors += 1
                if server_errors > SERVER_ERROR_RETRIES:
                    raise
            log(f"    attempt {attempt} failed ({error}); retrying in {RETRY_WAIT_SECONDS}s")
            time.sleep(RETRY_WAIT_SECONDS)
            attempt += 1


def parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE))
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("The model output did not contain a JSON object.")
        parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("The model output JSON must be an object.")
    return parsed


# ---------------------------------------------------------------- retrieval (bm25.py and dense.py)

CUTOFFS = (1, 5, 10, 100)
MRR_CUTOFF = 10
RARE_TERMS = 3  # postings intersected to find the candidate fields of a passage


def make_bm25_tokenizer(language: str):
    """Lowercase, no accents, no punctuation, no spaCy stopwords; no stemming or lemmatization."""
    import importlib
    import unicodedata

    def strip_accents(text: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))

    stop = importlib.import_module(f"spacy.lang.{language}.stop_words").STOP_WORDS  # word list only, no model
    stopwords = {strip_accents(w.lower()) for w in stop}
    token = re.compile(r"\w+")

    def tokenize(text: str) -> list[str]:
        return [t for t in token.findall(strip_accents(text.lower()).replace("_", " ")) if t not in stopwords]
    return tokenize


class BM25Index:
    """Inverted index with the BM25 weight of every (term, document) pair precomputed.
    IDF = ln(1 + (N - df + 0.5) / (df + 0.5)), which is never negative."""

    def __init__(self, documents, k1: float, b: float) -> None:
        from array import array
        from collections import Counter

        import numpy as np
        self.np = np
        self.vocabulary: dict[str, int] = {}
        term_ids, doc_ids, tfs, lengths = array("i"), array("i"), array("i"), []
        for doc_id, tokens in enumerate(documents):
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                term_ids.append(self.vocabulary.setdefault(term, len(self.vocabulary)))
                doc_ids.append(doc_id)
                tfs.append(tf)
        lengths = np.asarray(lengths, dtype=np.float64)
        self.n_docs = len(lengths)
        terms = np.frombuffer(term_ids, dtype=np.int32)
        order = np.argsort(terms, kind="stable")
        self.doc_ids = np.frombuffer(doc_ids, dtype=np.int32)[order]
        tf = np.frombuffer(tfs, dtype=np.int32)[order].astype(np.float64)
        df = np.bincount(terms, minlength=len(self.vocabulary))
        self.offsets = np.concatenate(([0], np.cumsum(df)))
        idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))
        average = lengths.mean() if self.n_docs else 0.0
        norm = k1 * (1 - b + b * lengths[self.doc_ids] / average)
        self.weights = np.repeat(idf, df) * tf * (k1 + 1) / (tf + norm)
        self.lengths = lengths

    def known_terms(self, query: list[str]) -> list[str]:
        return sorted(t for t in set(query) if t in self.vocabulary)

    def scores(self, query: list[str]):
        result = self.np.zeros(self.n_docs, dtype=self.np.float64)
        for term in self.known_terms(query):  # fixed order: the same float sums in every run
            i = self.vocabulary[term]
            start, end = self.offsets[i], self.offsets[i + 1]
            result[self.doc_ids[start:end]] += self.weights[start:end]
        return result


class Fields:
    """Every non-empty text field of the full corpus, ordered by document id and by position in the document."""

    def __init__(self, corpus_path: Path, corpus_config: dict) -> None:
        import numpy as np
        documents = read_documents(load_json(corpus_path), corpus_config)
        ids = [doc_id for doc_id, _ in documents]
        if len(set(ids)) != len(ids):
            sys.exit("Repeated document ids in the corpus.")
        self.texts: list[str] = []
        self.owner: list[str] = []
        self.n_documents = len(documents)
        for doc_id, fields in sorted(documents, key=lambda d: d[0]):
            for value in fields.values():
                if isinstance(value, list):
                    value = "\n".join(str(v) for v in value if isinstance(v, str))
                if isinstance(value, str) and value.strip():
                    self.texts.append(value)  # unchanged, so text_match sees the original text
                    self.owner.append(doc_id)
        self.doc_ids: list[str] = []
        starts: list[int] = []
        for i, doc_id in enumerate(self.owner):
            if not self.doc_ids or self.doc_ids[-1] != doc_id:
                self.doc_ids.append(doc_id)
                starts.append(i)
        self.doc_starts = np.asarray(starts, dtype=np.int64)
        self.doc_position = {d: i for i, d in enumerate(self.doc_ids)}
        self.doc_range = {d: (starts[i], starts[i + 1] if i + 1 < len(starts) else len(self.texts))
                          for i, d in enumerate(self.doc_ids)}

    def doc_scores(self, scores):
        import numpy as np
        return np.maximum.reduceat(scores, self.doc_starts)

    def distinct(self) -> tuple[list[str], list[int]]:
        """Distinct texts (identical fields get one vector) and the distinct index of each field."""
        index: dict[str, int] = {}
        mapping = [index.setdefault(text, len(index)) for text in self.texts]
        return list(index), mapping


class SourceFinder:
    """Fields that contain a passage (any document), found through an inverted index and checked with text_match."""

    def __init__(self, fields: Fields, index: BM25Index, tokenize) -> None:
        self.fields, self.index, self.tokenize = fields, index, tokenize
        self.cache: dict[str, list[int]] = {}

    def candidates(self, passage: str):
        np = self.index.np
        terms = set(self.tokenize(passage))
        if not terms or any(t not in self.index.vocabulary for t in terms):
            return np.zeros(0, dtype=np.int32)
        ids = sorted((self.index.vocabulary[t] for t in terms),
                     key=lambda t: self.index.offsets[t + 1] - self.index.offsets[t])
        result = None
        for t in ids[:RARE_TERMS]:
            docs = self.index.doc_ids[self.index.offsets[t]:self.index.offsets[t + 1]]
            result = docs if result is None else np.intersect1d(result, docs, assume_unique=True)
        return result

    def find(self, passage: str, doc_id: str) -> list[int]:
        if passage not in self.cache:
            self.cache[passage] = sorted(d for d in self.candidates(passage).tolist()
                                         if text_match(passage, self.fields.texts[d]) != "not_found")
        matches = self.cache[passage]
        if not any(self.fields.owner[d] == doc_id for d in matches) and doc_id in self.fields.doc_range:
            start, end = self.fields.doc_range[doc_id]  # safety net: read the document's own fields
            extra = [d for d in range(start, end) if text_match(passage, self.fields.texts[d]) != "not_found"]
            matches = sorted(set(matches) | set(extra))
        return matches


def rank_of(scores, relevant: list[int], zero_is_miss: bool) -> int | None:
    """1-based rank of the best relevant item (ties broken by order), or None if missing (or score 0 in BM25)."""
    if not relevant:
        return None
    best = max(relevant, key=lambda d: (scores[d], -d))
    if zero_is_miss and scores[best] <= 0:
        return None
    above = int((scores > scores[best]).sum())
    tied_before = int((scores[:best] == scores[best]).sum())
    return above + tied_before + 1


def load_queries(dataset_path: Path) -> list[tuple[str, int, dict]]:
    dataset = load_json(dataset_path)
    return [(doc_id, position, q) for doc_id, questions in dataset.items() for position, q in enumerate(questions)]


def digest(texts: list[str]) -> str:
    """Hash of a list of texts, to tell whether saved vectors belong to the same fields."""
    import hashlib
    h = hashlib.sha256()
    for text in texts:
        h.update(text.encode("utf-8") + b"\0")
    return h.hexdigest()


def question_hash(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def report(name: str, ranks: list[int | None]) -> None:
    import statistics
    n = len(ranks)
    found = [r for r in ranks if r is not None]
    print(f"\n{name} ({n:,} questions)")
    if not n:
        return
    for k in CUTOFFS:
        hits = sum(r <= k for r in found)
        print(f"  Hit@{k:<3}: {hits / n:.1%} ({hits:,})")
    print(f"  MRR@{MRR_CUTOFF}: {sum(1 / r for r in found if r <= MRR_CUTOFF) / n:.3f}")
    median = statistics.median([r if r is not None else float("inf") for r in ranks])
    print(f"  median rank: {'not retrieved' if median == float('inf') else f'{median:g}'} | not retrieved: {n - len(found):,}")


def split_parts(text: str, splitter: SentenceSplitter, count, part_tokens: int, overhead: int) -> list[tuple[int, int]]:
    """Character spans of the parts of a text that does not fit in part_tokens (prefix included): whole sentences
    grouped while the sum of their counts fits, one sentence repeated at the border, long sentences split by
    words in halves; a part whose whole text does not fit is split in halves. count(text) excludes the prefix."""
    budget = part_tokens - overhead

    def units(start: int, end: int) -> list[tuple[int, int, int]]:
        n = count(text[start:end])
        if n <= budget:
            return [(start, end, n)]
        words = [m.span() for m in re.finditer(r"\S+", text[start:end])]
        if len(words) >= 2:
            middle = start + words[len(words) // 2][0]
        elif end - start >= 2:  # one sequence with no spaces: split by characters
            middle = (start + end) // 2
        else:
            sys.exit("A single character does not fit in a part.")
        return units(start, middle) + units(middle, end)

    pieces: list[tuple[int, int, int]] = []
    for sentence in splitter.spans(text):
        pieces += units(sentence["start_char"], sentence["end_char"])
    groups, i = [], 0
    while i < len(pieces):
        j, total = i, 0
        while j < len(pieces) and total + pieces[j][2] <= budget:
            total += pieces[j][2]
            j += 1
        groups.append(pieces[i:j])
        if j == len(pieces):
            break
        overlap = j - 1 > i and pieces[j - 1][2] + pieces[j][2] <= budget
        i = j - 1 if overlap else j

    def checked(group: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
        start, end = group[0][0], group[-1][1]
        if len(group) == 1 or count(text[start:end]) <= budget:
            return [(start, end)]
        middle = len(group) // 2
        return checked(group[:middle]) + checked(group[middle:])

    spans = [span for group in groups for span in checked(group)]
    covered = [False] * len(text)
    for start, end in spans:
        covered[start:end] = [True] * (end - start)
    if any(not c.isspace() and not covered[k] for k, c in enumerate(text)):
        sys.exit("Splitting error: part of a text was left out of the parts.")
    return spans


class TokenCounter:
    """Token counts for an embedding model: the model's SentencePiece tokenizer if given, else Ollama's count.
    The prefix overhead (prefix plus special tokens) is always counted by Ollama, once."""

    def __init__(self, url: str, model: str, prefix: str, tokenizer: Path | None, timeout: int = 600) -> None:
        self.url, self.model, self.prefix, self.timeout = url, model, prefix, timeout
        self.processor = None
        if tokenizer:
            import sentencepiece
            self.processor = sentencepiece.SentencePieceProcessor(model_proto=Path(tokenizer).read_bytes())
        self.overhead = self.ollama_count("")

    def ollama_count(self, text: str) -> int:
        try:
            response = http_json(f"{self.url}/api/embed", {"model": self.model, "input": [self.prefix + text],
                                                            "truncate": False}, self.timeout)
        except RuntimeError as error:
            if "context" in str(error).lower():  # longer than the model's context: it must be split
                return 10 ** 9
            raise
        if "prompt_eval_count" not in response:
            sys.exit("Ollama did not report prompt_eval_count in /api/embed; update Ollama.")
        return int(response["prompt_eval_count"])

    def __call__(self, text: str) -> int:
        """Tokens of the text without the prefix."""
        if self.processor is not None:
            return len(self.processor.encode(text))
        return self.ollama_count(text) - self.overhead
