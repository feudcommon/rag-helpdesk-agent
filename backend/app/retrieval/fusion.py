"""Reciprocal Rank Fusion (RRF): merge several ranked result lists into one.

Dense search scores are cosine similarities (0 to 1); BM25 scores are unbounded numbers on a
different scale, so they can't be added directly. RRF ignores the scores and uses only the
*positions*: each list gives a chunk 1/(k + rank) points, and the points are summed.
A chunk that appears near the top of BOTH lists beats one that is first in only one.
"""

from collections.abc import Sequence

from app.retrieval.types import RetrievedChunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]], k: int = 60
) -> list[RetrievedChunk]:
    points: dict[str, float] = {}
    merged: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            chunk_id = item.chunk.id
            points[chunk_id] = points.get(chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk_id not in merged:
                merged[chunk_id] = RetrievedChunk(item.chunk, 0.0, dict(item.extra))
            else:
                merged[chunk_id].extra.update(item.extra)  # keep both dense and bm25 scores

    fused: list[RetrievedChunk] = []
    for chunk_id in sorted(points, key=lambda cid: (-points[cid], cid)):
        item = merged[chunk_id]
        item.score = points[chunk_id]
        item.extra["rrf"] = points[chunk_id]
        fused.append(item)
    return fused
