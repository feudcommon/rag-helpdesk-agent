"""Reranker interface.

Stage one (vector + keyword search) is fast but approximate: it looks at the question and each
chunk *separately*. A reranker reads the question and one chunk *together* and judges how
well the chunk answers it. That is slower, so it only runs on a short candidate list.
"""

from abc import ABC, abstractmethod


class Reranker(ABC):
    @abstractmethod
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Relevance of each passage to the query, as a number from 0 to 1 (higher = better)."""

    def warm_up(self) -> None:  # noqa: B027 - optional hook, intentionally not abstract
        """Load any heavy resources ahead of the first request."""
