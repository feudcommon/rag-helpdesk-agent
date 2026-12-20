"""The retriever: question in, evidence (or an honest "not confident") out.

    question
       |-- dense search (meaning)   --\
       |                               +--> RRF fusion --> reranker --> confidence gate
       |-- keyword search (BM25)    --/

The confidence gate is the main hallucination control: if even the best chunk scores
below the threshold, `confident` is False and the chat layer will say "I don't have enough
information" WITHOUT calling the LLM at all.
"""

import re
import time
from dataclasses import dataclass, field

from app.core.exceptions import ValidationFailedError
from app.core.logging import get_logger
from app.retrieval.embeddings.base import EmbeddingProvider
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword import KeywordSearcher
from app.retrieval.rerankers.base import Reranker
from app.retrieval.types import RetrievedChunk
from app.retrieval.vector_store.base import VectorStore

logger = get_logger(__name__)


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]  # evidence that passed the gate, best first (at most top_k)
    confident: bool  # True when at least one chunk passed the gate
    top_score: float | None  # best reranker score seen, even if it failed the gate
    threshold: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    # Every stage's ranking, kept for debugging and for the evaluation script.
    stages: dict[str, list[RetrievedChunk]] = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        keyword: KeywordSearcher,
        reranker: Reranker,
        *,
        default_top_k: int = 4,
        candidate_k: int = 20,
        rerank_pool: int = 15,
        rrf_k: int = 60,
        threshold: float = 0.2,
    ) -> None:
        self._embedder = embedder
        self._store = vector_store
        self._keyword = keyword
        self._reranker = reranker
        self._default_top_k = default_top_k
        self._candidate_k = candidate_k
        self._rerank_pool = rerank_pool
        self._rrf_k = rrf_k
        self._threshold = threshold

    @property
    def threshold(self) -> float:
        return self._threshold

    def warm_up(self) -> None:
        _ = self._embedder.dimension
        self._reranker.warm_up()
        self._keyword.refresh()

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult:
        query = re.sub(r"\s+", " ", query).strip()
        if not query:
            raise ValidationFailedError("The question is empty.")
        top_k = top_k or self._default_top_k
        timings: dict[str, float] = {}
        started_all = time.perf_counter()

        started = time.perf_counter()
        dense = self._store.search(self._embedder.embed_query(query), self._candidate_k)
        timings["dense_ms"] = _ms(started)

        started = time.perf_counter()
        keyword = self._keyword.search(query, self._candidate_k)
        timings["keyword_ms"] = _ms(started)

        started = time.perf_counter()
        fused = reciprocal_rank_fusion([dense, keyword], k=self._rrf_k)
        timings["fusion_ms"] = _ms(started)

        started = time.perf_counter()
        pool = fused[: self._rerank_pool]
        scores = self._reranker.score(query, [c.chunk.text for c in pool])
        reranked: list[RetrievedChunk] = []
        for item, score in zip(pool, scores, strict=True):
            item.extra["rerank"] = score
            reranked.append(RetrievedChunk(item.chunk, score, item.extra))
        reranked.sort(key=lambda c: -c.score)  # stable: ties keep their fused order
        timings["rerank_ms"] = _ms(started)

        evidence = [c for c in reranked if c.score >= self._threshold][:top_k]
        top_score = reranked[0].score if reranked else None
        timings["total_ms"] = _ms(started_all)

        logger.info(
            "retrieval_completed",
            extra={
                "dense_hits": len(dense),
                "keyword_hits": len(keyword),
                "reranked": len(reranked),
                "kept": len(evidence),
                "top_score": None if top_score is None else round(top_score, 4),
                "confident": bool(evidence),
                **timings,
            },
        )
        return RetrievalResult(
            query=query,
            chunks=evidence,
            confident=bool(evidence),
            top_score=top_score,
            threshold=self._threshold,
            timings_ms=timings,
            stages={"dense": dense, "keyword": keyword, "fused": fused, "reranked": reranked},
        )


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
