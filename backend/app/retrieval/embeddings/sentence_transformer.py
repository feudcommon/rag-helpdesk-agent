"""Local embedding model via sentence-transformers (free, no API key, runs on CPU)."""

import os
import threading
from typing import Any

from app.core.exceptions import EmbeddingModelError
from app.core.logging import get_logger
from app.retrieval.embeddings.base import EmbeddingProvider

logger = get_logger(__name__)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class SentenceTransformerEmbedder(EmbeddingProvider):
    def __init__(self, model_name: str, query_instruction: str = "", batch_size: int = 32) -> None:
        self._model_name = model_name
        self._query_instruction = query_instruction
        self._batch_size = batch_size
        self._model: Any = None
        self._lock = threading.Lock()

    def load(self) -> Any:
        """Load the model once (thread-safe). The first call may download ~130 MB."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        logger.info("embedding_model_loading", extra={"model": self._model_name})
                        self._model = SentenceTransformer(self._model_name)
                        logger.info("embedding_model_ready", extra={"model": self._model_name})
                    except Exception as exc:
                        logger.error("embedding_model_failed", extra={"detail": str(exc)})
                        raise EmbeddingModelError(
                            f"Could not load embedding model '{self._model_name}'. "
                            "Check your internet connection (needed for the first download)."
                        ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        model = self.load()
        # sentence-transformers 6.x renamed this method; support both names.
        getter = getattr(model, "get_embedding_dimension", None)
        if getter is None:
            getter = model.get_sentence_embedding_dimension
        return int(getter())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.load().encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,  # unit length, so cosine similarity == dot product
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self.load().encode(
            self._query_instruction + text, normalize_embeddings=True, show_progress_bar=False
        )
        return [float(x) for x in vector]
