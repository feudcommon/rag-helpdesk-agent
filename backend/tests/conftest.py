"""Shared fixtures. Tests use throw-away databases/vector stores and never touch a real LLM."""

import os

# Must be set before the app is imported: tests never run model warm-up or DB recovery.
os.environ["RUN_STARTUP_TASKS"] = "false"

from collections.abc import Iterator  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import StaticPool, create_engine  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402

from app.api.deps import (  # noqa: E402
    get_chat_service,
    get_document_service,
    get_retriever,
    get_session_store,
)
from app.core.config import Settings, get_settings  # noqa: E402
from app.database.models import Base  # noqa: E402
from app.database.session import build_engine, get_db  # noqa: E402
from app.generation.chat_service import ChatService  # noqa: E402
from app.generation.llm.base import ChatMessage, LLMProvider  # noqa: E402
from app.generation.llm.factory import get_llm_provider  # noqa: E402
from app.generation.query_rewriter import QueryRewriter  # noqa: E402
from app.ingestion.chunker import Chunker  # noqa: E402
from app.ingestion.pipeline import IngestionPipeline  # noqa: E402
from app.ingestion.service import DocumentService  # noqa: E402
from app.main import create_app  # noqa: E402
from app.memory.history_manager import HistoryManager  # noqa: E402
from app.memory.session_store import SessionStore  # noqa: E402
from app.retrieval.keyword import KeywordSearcher  # noqa: E402
from app.retrieval.retriever import Retriever  # noqa: E402
from app.retrieval.vector_store.chroma_store import ChromaVectorStore  # noqa: E402
from tests.fakes import HashingEmbedder, OverlapReranker, ScriptedLLM  # noqa: E402

ADMIN_KEY = "test-key"


class FakeLLM(LLMProvider):
    """Deterministic stand-in for a real LLM."""

    def __init__(self, reachable: bool = True, reply: str = "fake reply") -> None:
        self.reachable = reachable
        self.reply = reply
        self.calls: list[list[ChatMessage]] = []

    async def complete(self, messages, *, temperature=None, max_tokens=None) -> str:  # type: ignore[no-untyped-def]
        self.calls.append(messages)
        return self.reply

    async def stream(self, messages, *, temperature=None, max_tokens=None):  # type: ignore[no-untyped-def]
        self.calls.append(messages)
        for word in self.reply.split():
            yield word + " "

    async def healthcheck(self) -> bool:
        return self.reachable


@pytest.fixture
def db_session() -> Iterator[Session]:
    # StaticPool keeps one shared connection so the in-memory DB survives across threads.
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    yield session
    session.close()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def session_factory(tmp_path: Path) -> sessionmaker[Session]:
    engine = build_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def vector_store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="test")


@pytest.fixture
def chunker() -> Chunker:
    return Chunker(chunk_size=300, chunk_overlap=40, min_chars=20)


@pytest.fixture
def pipeline(
    embedder: HashingEmbedder, vector_store: ChromaVectorStore, chunker: Chunker
) -> IngestionPipeline:
    return IngestionPipeline(embedder, vector_store, chunker)


@pytest.fixture
def document_service(
    session_factory: sessionmaker[Session],
    pipeline: IngestionPipeline,
    vector_store: ChromaVectorStore,
    tmp_path: Path,
) -> DocumentService:
    return DocumentService(
        session_factory=session_factory,
        pipeline=pipeline,
        vector_store=vector_store,
        upload_dir=tmp_path / "uploads",
        max_upload_bytes=200_000,
    )


@pytest.fixture
def reranker() -> OverlapReranker:
    return OverlapReranker()


@pytest.fixture
def retriever(
    embedder: HashingEmbedder, vector_store: ChromaVectorStore, reranker: OverlapReranker
) -> Retriever:
    return Retriever(
        embedder,
        vector_store,
        KeywordSearcher(vector_store),
        reranker,
        default_top_k=3,
        candidate_k=10,
        rerank_pool=8,
        threshold=0.5,
    )


@pytest.fixture
def scripted_llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture
def session_store(session_factory: sessionmaker[Session]) -> SessionStore:
    return SessionStore(session_factory)


@pytest.fixture
def chat_service(
    session_store: SessionStore, retriever: Retriever, scripted_llm: ScriptedLLM
) -> ChatService:
    return ChatService(
        store=session_store,
        retriever=retriever,
        llm=scripted_llm,
        history=HistoryManager(max_messages=6, max_chars=2000, assistant_max_chars=500),
        rewriter=QueryRewriter(scripted_llm),
        context_max_chars=4500,
        answer_max_tokens=500,
    )


@pytest.fixture
def client(
    db_session: Session,
    fake_llm: FakeLLM,
    document_service: DocumentService,
    retriever: Retriever,
    chat_service: ChatService,
    session_store: SessionStore,
) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_llm_provider] = lambda: fake_llm
    app.dependency_overrides[get_document_service] = lambda: document_service
    app.dependency_overrides[get_retriever] = lambda: retriever
    app.dependency_overrides[get_chat_service] = lambda: chat_service
    app.dependency_overrides[get_session_store] = lambda: session_store
    # Ignore any developer .env: tests must behave the same on every machine.
    app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,  # type: ignore[call-arg]
        admin_api_key=ADMIN_KEY,
    )
    with TestClient(app) as c:
        yield c


@pytest.fixture
def admin_headers() -> dict[str, str]:
    return {"X-API-Key": ADMIN_KEY}
