"""API schemas for the retrieval ("search") endpoint."""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceOut(BaseModel):
    """One piece of evidence, with everything needed to trace it back to a document."""

    doc_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str
    score: float  # final (reranker) relevance, 0-1
    dense_score: float | None = None
    keyword_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    confident: bool
    top_score: float | None
    threshold: float
    results: list[SourceOut]
    timings_ms: dict[str, float]
