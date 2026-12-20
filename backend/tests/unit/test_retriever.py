import pytest

from app.core.exceptions import ValidationFailedError
from app.retrieval.keyword import KeywordSearcher
from app.retrieval.retriever import Retriever
from app.retrieval.types import Chunk
from app.retrieval.vector_store.chroma_store import ChromaVectorStore
from tests.fakes import HashingEmbedder, OverlapReranker

TEXTS = [
    "To factory reset the router hold the reset button for ten seconds until the lights blink.",
    "ERR-4012 means no WAN signal so check that the coaxial cable is screwed in tightly.",
    "Invoices are emailed on the first day of every month and payment is due in fourteen days.",
    "Rental equipment must be returned within fourteen days of cancellation or a fee applies.",
    "Support is available every day from eight in the morning until ten at night by phone.",
]


@pytest.fixture
def indexed(vector_store: ChromaVectorStore, embedder: HashingEmbedder) -> ChromaVectorStore:
    chunks = [
        Chunk(f"d:{i}", "d", "guide.txt", text, i, page=i + 1) for i, text in enumerate(TEXTS)
    ]
    vector_store.add_chunks(chunks, embedder.embed_documents(TEXTS))
    return vector_store


def build(
    store: ChromaVectorStore,
    reranker: OverlapReranker,
    *,
    threshold: float = 0.5,
    top_k: int = 3,
    rerank_pool: int = 15,
) -> Retriever:
    return Retriever(
        HashingEmbedder(),
        store,
        KeywordSearcher(store),
        reranker,
        default_top_k=top_k,
        rerank_pool=rerank_pool,
        threshold=threshold,
    )


def test_answerable_question_returns_the_right_evidence(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    result = build(indexed, reranker).retrieve("when are invoices emailed every month")
    assert result.confident
    assert result.chunks[0].chunk.id == "d:2"
    assert result.chunks[0].chunk.page == 3  # metadata survives the whole pipeline
    assert result.top_score is not None and result.top_score >= result.threshold


def test_unanswerable_question_is_not_confident_and_returns_no_evidence(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    result = build(indexed, reranker).retrieve("do you sell mobile phone plans")
    assert not result.confident
    assert result.chunks == []
    assert result.top_score is not None and result.top_score < result.threshold


def test_exact_code_is_found_through_keyword_search(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    result = build(indexed, reranker, threshold=0.3).retrieve("ERR-4012")
    assert result.chunks[0].chunk.id == "d:1"
    assert "bm25" in result.chunks[0].extra


def test_both_search_methods_feed_the_candidates(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    result = build(indexed, reranker).retrieve("equipment returned after cancellation")
    assert result.stages["dense"] and result.stages["keyword"]
    top = result.stages["reranked"][0]
    assert {"dense", "bm25", "rrf", "rerank"} <= set(top.extra)


def test_top_k_limits_evidence_but_not_considered_candidates(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    retriever = build(indexed, reranker, threshold=0.0)
    assert len(retriever.retrieve("router lights month phone", top_k=2).chunks) == 2
    assert len(retriever.retrieve("router lights month phone", top_k=5).chunks) == 5


def test_evidence_is_sorted_best_first(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    result = build(indexed, reranker, threshold=0.0).retrieve("reset router button lights")
    scores = [c.score for c in result.chunks]
    assert scores == sorted(scores, reverse=True)


def test_threshold_is_inclusive_and_controls_the_gate(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    query = "invoices emailed"  # the stand-in reranker scores the invoice chunk exactly 1.0
    assert build(indexed, reranker, threshold=1.0).retrieve(query).confident
    assert not build(indexed, reranker, threshold=1.01).retrieve(query).confident


def test_reranker_only_sees_the_pool_size(indexed: ChromaVectorStore) -> None:
    reranker = OverlapReranker()
    build(indexed, reranker, rerank_pool=2, threshold=0.0).retrieve(
        "router invoices phone equipment"
    )
    assert reranker.calls[0][1] == 2


def test_empty_knowledge_base_is_handled(
    vector_store: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    result = build(vector_store, reranker).retrieve("anything at all")
    assert not result.confident and result.chunks == [] and result.top_score is None


def test_blank_question_is_rejected(indexed: ChromaVectorStore, reranker: OverlapReranker) -> None:
    with pytest.raises(ValidationFailedError):
        build(indexed, reranker).retrieve("   \n ")


def test_whitespace_in_the_question_is_normalised(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    assert build(indexed, reranker).retrieve("  invoices \n  emailed  ").query == "invoices emailed"


def test_deleted_documents_disappear_from_results(
    indexed: ChromaVectorStore, reranker: OverlapReranker
) -> None:
    retriever = build(indexed, reranker)
    assert retriever.retrieve("invoices emailed").confident
    indexed.delete_document("d")
    assert not retriever.retrieve("invoices emailed").confident


def test_timings_are_reported(indexed: ChromaVectorStore, reranker: OverlapReranker) -> None:
    timings = build(indexed, reranker).retrieve("invoices").timings_ms
    assert {"dense_ms", "keyword_ms", "fusion_ms", "rerank_ms", "total_ms"} <= set(timings)
