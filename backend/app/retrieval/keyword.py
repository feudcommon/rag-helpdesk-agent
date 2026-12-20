"""Keyword search with BM25.

Semantic search matches *meaning*; keyword search matches *exact words*. They fail in
opposite ways: embeddings can miss a literal code like "ERR-4012", while BM25 cannot
understand a paraphrase. Combining them (see fusion.py) covers both.

BM25 in one paragraph: a chunk scores higher when it contains the query's words
(term frequency), when those words are rare across all chunks (inverse document
frequency, so "ERR-4012" counts far more than "router"), and it avoids favouring long
chunks just because they contain more words (length normalisation).
"""

import math
import re
import threading
from collections import Counter

from app.retrieval.types import Chunk, RetrievedChunk
from app.retrieval.vector_store.base import VectorStore

_STOPWORDS = frozenset(
    "a an and are as at be but by can could do does for from had has have how i if in into is "  # noqa: SIM905
    "it its me my of on or our so than that the their them then there these they this to was "
    "we were what when where which who why will with would you your".split()
)
# Keeps compound tokens such as "err-4012", "192.168.1.1" or "1-800-555-0142" in one piece.
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_SEPARATORS = re.compile(r"[-_./]")


def _stem(token: str) -> str:
    """A deliberately tiny stemmer so 'invoices' matches 'invoice'."""
    if any(ch.isdigit() for ch in token):
        return token
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case, split into words, drop stop-words, keep compound codes AND their parts."""
    tokens: list[str] = []
    for match in _TOKEN.findall(text.lower()):
        parts = _SEPARATORS.split(match)
        for candidate in [match, *parts] if len(parts) > 1 else [match]:
            if len(candidate) > 1 and candidate not in _STOPWORDS:
                tokens.append(_stem(candidate))
    return tokens


class Bm25Index:
    """An immutable in-memory BM25 index over a list of chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._postings: dict[str, list[tuple[int, int]]] = {}  # term -> [(chunk idx, tf)]
        self._lengths: list[int] = []
        for index, chunk in enumerate(chunks):
            counts = Counter(tokenize(chunk.text))
            self._lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self._postings.setdefault(term, []).append((index, tf))
        self._avg_len = (sum(self._lengths) / len(chunks)) if chunks else 0.0

    def __len__(self) -> int:
        return len(self._chunks)

    def _idf(self, doc_freq: int) -> float:
        # The "+1" inside the log keeps IDF positive even for words in most chunks.
        n = len(self._chunks)
        return math.log(1 + (n - doc_freq + 0.5) / (doc_freq + 0.5))

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(len(postings))
            for index, tf in postings:
                norm = 1 - self._b + self._b * (self._lengths[index] / self._avg_len)
                scores[index] = scores.get(index, 0.0) + idf * (
                    tf * (self._k1 + 1) / (tf + self._k1 * norm)
                )
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=score, extra={"bm25": score})
            for i, score in ranked
        ]


class KeywordSearcher:
    """Keeps a BM25 index in step with the vector store.

    The index lives in memory, so it must be rebuilt whenever documents are added or
    deleted. The vector store's `generation` counter tells us when; the rebuild happens
    lazily on the next search (a fraction of a second for thousands of chunks).
    """

    def __init__(self, store: VectorStore) -> None:
        self._store = store
        self._index: Bm25Index | None = None
        self._built_generation = -1
        self._lock = threading.Lock()

    def refresh(self) -> Bm25Index:
        generation = self._store.generation  # read BEFORE loading, so a racing write
        if self._index is None or generation != self._built_generation:  # triggers a rebuild
            with self._lock:
                if self._index is None or generation != self._built_generation:
                    self._index = Bm25Index(self._store.get_all_chunks())
                    self._built_generation = generation
        assert self._index is not None
        return self._index

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        return self.refresh().search(query, top_k)
