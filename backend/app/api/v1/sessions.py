"""Chat session endpoints.

There is intentionally no "list all sessions" endpoint: a session id is the visitor's only
credential, so sessions can only be reached by someone who already holds the id.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response

from app.api.deps import get_session_store
from app.memory.session_store import SessionStore
from app.schemas.chat import SESSION_ID_PATTERN, MessageList, MessageOut, SessionOut

router = APIRouter(prefix="/sessions", tags=["sessions"])

StoreDep = Annotated[SessionStore, Depends(get_session_store)]
SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


@router.post("", response_model=SessionOut, status_code=201, summary="Start a new conversation")
def create_session(store: StoreDep) -> SessionOut:
    return SessionOut.model_validate(store.create())


@router.get("/{session_id}/messages", response_model=MessageList, summary="Conversation history")
def get_messages(session_id: SessionId, store: StoreDep) -> MessageList:
    return MessageList(
        session_id=session_id,
        items=[MessageOut.model_validate(m) for m in store.messages(session_id)],
    )


@router.delete("/{session_id}", status_code=204, summary="Delete a conversation")
def delete_session(session_id: SessionId, store: StoreDep) -> Response:
    store.delete(session_id)
    return Response(status_code=204)
