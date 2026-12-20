"""Plain data types shared by ingestion and retrieval."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    """A piece of a document, ready to be embedded and stored."""

    id: str  # f"{doc_id}:{chunk_index}"
    doc_id: str
    filename: str
    text: str
    chunk_index: int
    page: int | None = None  # None for formats without real pages (TXT, DOCX)


@dataclass
class RetrievedChunk:
    """A chunk returned by search, with the score from whichever stage produced it."""

    chunk: Chunk
    score: float
    extra: dict[str, float] = field(default_factory=dict)  # e.g. dense/bm25/rerank scores
