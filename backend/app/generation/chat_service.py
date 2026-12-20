"""The chat service: one question in, a grounded and cited answer out.

    load history -> rewrite follow-up -> retrieve evidence -> confidence gate
        -> (no evidence) honest "I don't know", LLM never called
        -> (evidence)    build prompt -> stream answer -> validate citations -> save

Events are produced as (name, data) pairs:  meta, token (many), done.
`stream()` turns failures into an `error` event (an HTTP stream can't change its status code
once it has started); `answer()` lets exceptions propagate so the API returns a normal error.
"""

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from app.core.exceptions import AppError, LLMUnavailableError
from app.core.logging import get_logger
from app.generation.citations import extract_citations
from app.generation.llm.base import LLMProvider
from app.generation.prompts import (
    NO_ANSWER_REPLY,
    build_answer_messages,
    build_context,
    is_no_answer,
    source_label,
)
from app.generation.query_rewriter import QueryRewriter
from app.memory.history_manager import HistoryManager
from app.memory.session_store import SessionStore
from app.retrieval.retriever import Retriever
from app.retrieval.types import RetrievedChunk

logger = get_logger(__name__)

Event = tuple[str, dict[str, Any]]


@dataclass
class ChatResult:
    session_id: str
    message_id: int
    answer: str
    confident: bool
    sources: list[dict[str, Any]]
    rewritten_query: str | None


def _source_dict(ref: int, item: RetrievedChunk, cited: bool) -> dict[str, Any]:
    c = item.chunk
    return {
        "ref": ref,
        "doc_id": c.doc_id,
        "filename": c.filename,
        "page": c.page,
        "chunk_index": c.chunk_index,
        "text": c.text,
        "score": round(item.score, 4),
        "cited": cited,
    }


class ChatService:
    def __init__(
        self,
        *,
        store: SessionStore,
        retriever: Retriever,
        llm: LLMProvider,
        history: HistoryManager,
        rewriter: QueryRewriter,
        context_max_chars: int,
        answer_max_tokens: int,
    ) -> None:
        self._store = store
        self._retriever = retriever
        self._llm = llm
        self._history = history
        self._rewriter = rewriter
        self._context_max_chars = context_max_chars
        self._answer_max_tokens = answer_max_tokens

    async def open_session(self, session_id: str | None) -> str:
        """Create a session, or confirm that the given one exists (raises NotFoundError)."""
        if session_id is None:
            return (await asyncio.to_thread(self._store.create)).id
        await asyncio.to_thread(self._store.get, session_id)
        return session_id

    async def answer(self, session_id: str, message: str) -> ChatResult:
        final: dict[str, Any] = {}
        async for name, data in self._run(session_id, message):
            if name == "done":
                final = data
        return ChatResult(
            session_id=session_id,
            message_id=final["message_id"],
            answer=final["answer"],
            confident=final["confident"],
            sources=final["sources"],
            rewritten_query=final["rewritten_query"],
        )

    async def stream(self, session_id: str, message: str) -> AsyncIterator[Event]:
        try:
            async for event in self._run(session_id, message):
                yield event
        except AppError as exc:
            yield "error", {"code": exc.code, "message": exc.message}
        except Exception:
            logger.exception("chat_stream_crashed")
            yield "error", {"code": "internal_error", "message": "An unexpected error occurred."}

    async def _run(self, session_id: str, message: str) -> AsyncIterator[Event]:
        started = time.perf_counter()

        turns = await asyncio.to_thread(self._store.history, session_id, self._history.max_messages)
        history = self._history.build(turns)

        t0 = time.perf_counter()
        rewrite = await self._rewriter.rewrite(message, history)
        rewrite_ms = _ms(t0)
        rewritten = rewrite.query if rewrite.changed else None
        yield "meta", {"session_id": session_id, "rewritten_query": rewritten}

        retrieval = await asyncio.to_thread(self._retriever.retrieve, rewrite.query)

        sources: list[dict[str, Any]] = []
        prompt_chars = 0
        t0 = time.perf_counter()
        if not retrieval.confident:
            # The main hallucination control: no evidence means no LLM call at all.
            answer, confident = NO_ANSWER_REPLY, False
            yield "token", {"text": answer}
        else:
            context, used = build_context(retrieval.chunks, self._context_max_chars)
            prompt = build_answer_messages(history, context, message, rewritten)
            prompt_chars = sum(len(m.content) for m in prompt)
            parts: list[str] = []
            async for piece in self._llm.stream(prompt, max_tokens=self._answer_max_tokens):
                parts.append(piece)
                yield "token", {"text": piece}
            raw = "".join(parts).strip()
            if not raw:
                raise LLMUnavailableError("The language model returned an empty answer.")

            answer, cited = extract_citations(raw, len(used))
            if is_no_answer(raw):
                # The passages looked relevant but did not contain the answer: don't show them.
                confident = False
            else:
                confident = True
                sources = [_source_dict(i, c, i in cited) for i, c in enumerate(used, start=1)]
        generation_ms = _ms(t0)

        message_id = await asyncio.to_thread(
            self._store.add_exchange, session_id, message, answer, sources, rewritten
        )
        logger.info(
            "chat_completed",
            extra={
                "confident": confident,
                "sources": len(sources),
                "cited": sum(1 for s in sources if s["cited"]),
                "question_chars": len(message),
                "rewritten_query": rewritten[:200] if rewritten else None,
                "prompt_chars": prompt_chars,
                "est_prompt_tokens": prompt_chars // 4,
                "rewrite_ms": rewrite_ms,
                "retrieval_ms": retrieval.timings_ms.get("total_ms"),
                "generation_ms": generation_ms,
                "total_ms": _ms(started),
                "top_source": source_label(retrieval.chunks[0]) if retrieval.chunks else None,
            },
        )
        yield (
            "done",
            {
                "message_id": message_id,
                "answer": answer,
                "confident": confident,
                "sources": sources,
                "rewritten_query": rewritten,
            },
        )


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
