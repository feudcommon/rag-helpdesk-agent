"""Chat endpoints.

POST /chat         - one JSON response (simple clients, tests)
POST /chat/stream  - Server-Sent Events: words appear as they are generated (the web UI)
"""

import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import get_chat_service
from app.core.config import Settings, get_settings
from app.core.exceptions import ValidationFailedError
from app.generation.chat_service import ChatService
from app.schemas.chat import ChatRequest, ChatResponse, ChatSourceOut

router = APIRouter(tags=["chat"])

ServiceDep = Annotated[ChatService, Depends(get_chat_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def _check_length(message: str, settings: Settings) -> None:
    if len(message) > settings.max_message_chars:
        raise ValidationFailedError(
            f"The message is too long (maximum {settings.max_message_chars} characters)."
        )


@router.post("/chat", response_model=ChatResponse, summary="Ask a question (single response)")
async def chat(body: ChatRequest, service: ServiceDep, settings: SettingsDep) -> ChatResponse:
    _check_length(body.message, settings)
    session_id = await service.open_session(body.session_id)
    result = await service.answer(session_id, body.message)
    return ChatResponse(
        session_id=result.session_id,
        message_id=result.message_id,
        answer=result.answer,
        confident=result.confident,
        sources=[ChatSourceOut(**s) for s in result.sources],
        rewritten_query=result.rewritten_query,
    )


def _sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/chat/stream", summary="Ask a question (streamed as Server-Sent Events)")
async def chat_stream(
    body: ChatRequest, service: ServiceDep, settings: SettingsDep
) -> StreamingResponse:
    _check_length(body.message, settings)
    # Resolved BEFORE streaming starts, so an unknown session is a normal 404 response.
    session_id = await service.open_session(body.session_id)

    async def events() -> AsyncIterator[str]:
        async for name, data in service.stream(session_id, body.message):
            yield _sse(name, data)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
