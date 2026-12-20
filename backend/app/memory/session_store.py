"""Persistence for chat sessions and messages (SQL database).

Isolation rule: every query here is scoped by `session_id`. There is deliberately NO method that
lists sessions across users, because a session id is the only credential a visitor has.
"""

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.exceptions import NotFoundError
from app.database.models import ChatSession, Message, MessageRole


class SessionStore:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create(self) -> ChatSession:
        with self._session_factory() as db:
            session = ChatSession()
            db.add(session)
            db.commit()
            return session

    def get(self, session_id: str) -> ChatSession:
        with self._session_factory() as db:
            session = db.get(ChatSession, session_id)
            if session is None:
                raise NotFoundError("Chat session not found.")
            return session

    def history(self, session_id: str, limit: int) -> list[tuple[str, str]]:
        """The last `limit` messages of one session as (role, content), oldest first."""
        if limit <= 0:
            return []
        with self._session_factory() as db:
            rows = db.scalars(
                select(Message)
                .where(Message.session_id == session_id)
                .order_by(Message.id.desc())
                .limit(limit)
            ).all()
            return [(m.role.value, m.content) for m in reversed(rows)]

    def messages(self, session_id: str) -> list[Message]:
        with self._session_factory() as db:
            if db.get(ChatSession, session_id) is None:
                raise NotFoundError("Chat session not found.")
            return list(
                db.scalars(
                    select(Message).where(Message.session_id == session_id).order_by(Message.id)
                )
            )

    def add_exchange(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        sources: list[dict[str, Any]],
        rewritten_query: str | None,
    ) -> int:
        """Save a question and its answer together (never one without the other)."""
        with self._session_factory() as db:
            session = db.get(ChatSession, session_id)
            if session is None:
                raise NotFoundError("Chat session not found.")
            if session.title is None:
                session.title = " ".join(user_text.split())[:60]
            db.add(Message(session_id=session_id, role=MessageRole.USER, content=user_text))
            answer = Message(
                session_id=session_id,
                role=MessageRole.ASSISTANT,
                content=assistant_text,
                sources=sources,
                rewritten_query=rewritten_query,
            )
            db.add(answer)
            db.commit()
            return answer.id

    def delete(self, session_id: str) -> None:
        with self._session_factory() as db:
            session = db.get(ChatSession, session_id)
            if session is None:
                raise NotFoundError("Chat session not found.")
            db.delete(session)  # messages go too (cascade)
            db.commit()
