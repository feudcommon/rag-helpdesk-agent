"""Dependency providers: build long-lived objects once and hand them to endpoints.

Tests replace `get_document_service` through `app.dependency_overrides`, so the API can be
exercised with fake embeddings and a throw-away database.
"""

from functools import lru_cache

from app.core.config import get_settings
from app.database.session import get_session_factory
from app.generation.chat_service import ChatService
from app.generation.llm.factory import get_llm_provider
from app.generation.query_rewriter import QueryRewriter
from app.ingestion.chunker import Chunker
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.service import DocumentService
from app.memory.history_manager import HistoryManager
from app.memory.session_store import SessionStore
from app.retrieval.embeddings.factory import get_embedding_provider
from app.retrieval.keyword import KeywordSearcher
from app.retrieval.rerankers.factory import get_reranker
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store.factory import get_vector_store


@lru_cache
def get_document_service() -> DocumentService:
    s = get_settings()
    store = get_vector_store()
    pipeline = IngestionPipeline(
        embedder=get_embedding_provider(),
        vector_store=store,
        chunker=Chunker(s.chunk_size, s.chunk_overlap, s.min_chunk_chars),
    )
    return DocumentService(
        session_factory=get_session_factory(),
        pipeline=pipeline,
        vector_store=store,
        upload_dir=s.upload_dir,
        max_upload_bytes=s.max_upload_bytes,
    )


@lru_cache
def get_retriever() -> Retriever:
    s = get_settings()
    store = get_vector_store()
    return Retriever(
        embedder=get_embedding_provider(),
        vector_store=store,
        keyword=KeywordSearcher(store),
        reranker=get_reranker(),
        default_top_k=s.retrieval_top_k,
        candidate_k=s.retrieval_candidate_k,
        rerank_pool=s.retrieval_rerank_pool,
        rrf_k=s.retrieval_rrf_k,
        threshold=s.rerank_threshold,
    )


@lru_cache
def get_session_store() -> SessionStore:
    return SessionStore(get_session_factory())


@lru_cache
def get_chat_service() -> ChatService:
    s = get_settings()
    llm = get_llm_provider()
    return ChatService(
        store=get_session_store(),
        retriever=get_retriever(),
        llm=llm,
        history=HistoryManager(
            s.history_max_messages, s.history_max_chars, s.history_assistant_max_chars
        ),
        rewriter=QueryRewriter(llm),
        context_max_chars=s.context_max_chars,
        answer_max_tokens=s.answer_max_tokens,
    )
