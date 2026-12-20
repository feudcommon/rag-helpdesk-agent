"""Local cross-encoder reranker (sentence-transformers). Free, runs on CPU."""

import math
import threading
from typing import Any

from app.core.exceptions import EmbeddingModelError
from app.core.logging import get_logger
from app.retrieval.rerankers.base import Reranker

logger = get_logger(__name__)


def _sigmoid(x: float) -> float:
    x = max(-50.0, min(50.0, x))  # avoid overflow
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str, batch_size: int = 16) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: Any = None
        self._identity: Any = None  # asks the model for raw scores (we apply the sigmoid)
        self._lock = threading.Lock()

    def load(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        import torch
                        from sentence_transformers import CrossEncoder

                        logger.info("reranker_loading", extra={"model": self._model_name})
                        self._model = CrossEncoder(self._model_name)
                        self._identity = torch.nn.Identity()
                        logger.info("reranker_ready", extra={"model": self._model_name})
                    except Exception as exc:
                        logger.error("reranker_failed", extra={"detail": str(exc)})
                        raise EmbeddingModelError(
                            f"Could not load reranker model '{self._model_name}'. "
                            "Check your internet connection (needed for the first download)."
                        ) from exc
        return self._model

    def warm_up(self) -> None:
        self.load()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        model = self.load()
        # Raw model outputs ("logits") can be any number; the sigmoid maps them to 0-1.
        logits = model.predict(
            [(query, passage) for passage in passages],
            batch_size=self._batch_size,
            activation_fn=self._identity,
            show_progress_bar=False,
        )
        return [_sigmoid(float(x)) for x in logits]
