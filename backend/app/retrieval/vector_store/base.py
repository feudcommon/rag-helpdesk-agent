"""Vector store interface (Chroma implementation arrives in Step 2).

Swapping Chroma for pgvector or Qdrant means writing one new subclass of this class.
"""

from abc import ABC, abstractmethod

from app.retrieval.types import Chunk, RetrievedChunk


class VectorStore(ABC):
    @property
    @abstractmethod
    def generation(self) -> int:
        """Increases every time the stored chunks change. Lets derived indexes (such as the
        keyword index) notice they are out of date and rebuild themselves."""

    @abstractmethod
    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    @abstractmethod
    def search(self, query_embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Nearest chunks by vector similarity. Score is cosine similarity (higher = closer)."""

    @abstractmethod
    def delete_document(self, doc_id: str) -> None: ...

    @abstractmethod
    def get_document_chunks(self, doc_id: str) -> list[Chunk]:
        """All chunks of one document, ordered by chunk_index."""

    @abstractmethod
    def get_all_chunks(self) -> list[Chunk]:
        """Every stored chunk (used to rebuild the keyword index)."""

    @abstractmethod
    def count(self) -> int: ...
