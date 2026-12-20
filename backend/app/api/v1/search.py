"""Retrieval endpoint: shows what the knowledge base returns for a question, with scores.

Useful for debugging retrieval and for the admin UI's "test a search" box. The chat endpoint
(Step 4) calls the same Retriever internally.
"""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.deps import get_retriever
from app.retrieval.retriever import Retriever
from app.schemas.search import SearchRequest, SearchResponse, SourceOut

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse, summary="Search the knowledge base")
def search(
    body: SearchRequest, retriever: Annotated[Retriever, Depends(get_retriever)]
) -> SearchResponse:
    result = retriever.retrieve(body.query, top_k=body.top_k)
    return SearchResponse(
        query=result.query,
        confident=result.confident,
        top_score=result.top_score,
        threshold=result.threshold,
        timings_ms=result.timings_ms,
        results=[
            SourceOut(
                doc_id=c.chunk.doc_id,
                filename=c.chunk.filename,
                page=c.chunk.page,
                chunk_index=c.chunk.chunk_index,
                text=c.chunk.text,
                score=c.score,
                dense_score=c.extra.get("dense"),
                keyword_score=c.extra.get("bm25"),
            )
            for c in result.chunks
        ],
    )
