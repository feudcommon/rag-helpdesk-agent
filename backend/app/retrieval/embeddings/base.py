"""Embedding provider interface (implemented in Step 2)."""

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Length of the vectors this model produces."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many chunks (used during ingestion)."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed one search query. Some models treat queries differently from documents."""
