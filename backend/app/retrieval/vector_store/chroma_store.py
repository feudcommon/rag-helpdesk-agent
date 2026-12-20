"""ChromaDB implementation of the VectorStore interface (persistent, on local disk).

Each stored item is: id, embedding vector, the chunk text ("document"), and metadata
(doc_id, filename, chunk_index, page). We always supply our own embeddings, so Chroma never
downloads or runs a model of its own.
"""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.retrieval.types import Chunk, RetrievedChunk
from app.retrieval.vector_store.base import VectorStore

_WRITE_BATCH = 500
_READ_BATCH = 2000


class ChromaVectorStore(VectorStore):
    def __init__(
        self,
        persist_dir: Path | None = None,
        collection_name: str = "helpdesk_chunks",
        client: Any = None,
    ) -> None:
        self._client = client or chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        # Typed as Any on purpose: Chroma's own type hints mark every result field as
        # optional, and this class is the only place that talks to Chroma directly.
        # "cosine" space: distance = 1 - cosine similarity.
        self._generation = 0
        self._collection: Any = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    @property
    def generation(self) -> int:
        return self._generation

    @staticmethod
    def _to_chunk(chunk_id: str, text: str, meta: dict[str, Any]) -> Chunk:
        return Chunk(
            id=chunk_id,
            doc_id=str(meta["doc_id"]),
            filename=str(meta["filename"]),
            text=text,
            chunk_index=int(meta["chunk_index"]),
            page=int(meta["page"]) if "page" in meta else None,
        )

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for start in range(0, len(chunks), _WRITE_BATCH):
            batch = chunks[start : start + _WRITE_BATCH]
            metadatas: list[dict[str, str | int]] = []
            for c in batch:
                meta: dict[str, str | int] = {
                    "doc_id": c.doc_id,
                    "filename": c.filename,
                    "chunk_index": c.chunk_index,
                }
                if c.page is not None:  # Chroma metadata cannot hold None, so omit the key
                    meta["page"] = c.page
                metadatas.append(meta)
            # upsert = insert-or-update, so re-indexing never creates duplicates
            self._collection.upsert(
                ids=[c.id for c in batch],
                embeddings=embeddings[start : start + _WRITE_BATCH],
                documents=[c.text for c in batch],
                metadatas=metadatas,
            )
        self._generation += 1

    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0 or top_k <= 0:
            return []
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            similarity = 1.0 - float(distance)
            retrieved.append(
                RetrievedChunk(
                    chunk=self._to_chunk(chunk_id, text, meta),
                    score=similarity,
                    extra={"dense": similarity},
                )
            )
        return retrieved

    def delete_document(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})
        self._generation += 1

    def get_document_chunks(self, doc_id: str) -> list[Chunk]:
        result = self._collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
        chunks = [
            self._to_chunk(cid, text, meta)
            for cid, text, meta in zip(
                result["ids"], result["documents"], result["metadatas"], strict=True
            )
        ]
        return sorted(chunks, key=lambda c: c.chunk_index)

    def get_all_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = 0
        while True:
            result = self._collection.get(
                limit=_READ_BATCH, offset=offset, include=["documents", "metadatas"]
            )
            if not result["ids"]:
                break
            chunks.extend(
                self._to_chunk(cid, text, meta)
                for cid, text, meta in zip(
                    result["ids"], result["documents"], result["metadatas"], strict=True
                )
            )
            offset += _READ_BATCH
        return chunks

    def count(self) -> int:
        return int(self._collection.count())
