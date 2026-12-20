"""The ingestion pipeline: file -> text -> clean text -> chunks -> vectors -> vector store.

This class knows nothing about HTTP or the SQL database. It takes a file path and leaves
searchable chunks in the vector store, which makes it easy to test on its own.
"""

import time
from dataclasses import dataclass
from pathlib import Path

from app.core.exceptions import IngestionError
from app.core.logging import get_logger
from app.ingestion.chunker import Chunker
from app.ingestion.cleaner import clean_pages
from app.ingestion.loaders import load_document
from app.retrieval.embeddings.base import EmbeddingProvider
from app.retrieval.vector_store.base import VectorStore

logger = get_logger(__name__)

_NO_TEXT_MESSAGE = (
    "No readable text was found. If this is a scanned or image-only PDF, it needs OCR, "
    "which this app does not support."
)


@dataclass(frozen=True)
class IngestionResult:
    chunk_count: int
    page_count: int | None


class IngestionPipeline:
    def __init__(
        self, embedder: EmbeddingProvider, vector_store: VectorStore, chunker: Chunker
    ) -> None:
        self._embedder = embedder
        self._store = vector_store
        self._chunker = chunker

    def process(self, path: Path, file_type: str, doc_id: str, filename: str) -> IngestionResult:
        timings: dict[str, float] = {}

        started = time.perf_counter()
        raw_pages = load_document(path, file_type)
        pages = clean_pages(raw_pages, file_type)
        timings["load_clean_ms"] = _elapsed_ms(started)
        if not pages:
            raise IngestionError(_NO_TEXT_MESSAGE)

        started = time.perf_counter()
        chunks = self._chunker.split(pages, doc_id, filename)
        timings["chunk_ms"] = _elapsed_ms(started)
        if not chunks:
            raise IngestionError(_NO_TEXT_MESSAGE)

        started = time.perf_counter()
        embeddings = self._embedder.embed_documents([c.text for c in chunks])
        timings["embed_ms"] = _elapsed_ms(started)

        started = time.perf_counter()
        self._store.delete_document(doc_id)  # makes re-indexing idempotent
        try:
            self._store.add_chunks(chunks, embeddings)
        except Exception:
            self._store.delete_document(doc_id)  # never leave half a document behind
            raise
        timings["store_ms"] = _elapsed_ms(started)

        logger.info(
            "ingestion_completed",
            extra={"doc_id": doc_id, "file": filename, "chunks": len(chunks), **timings},
        )
        return IngestionResult(
            chunk_count=len(chunks),
            page_count=len(raw_pages) if file_type == "pdf" else None,
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
