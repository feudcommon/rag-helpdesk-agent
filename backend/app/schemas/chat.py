"""API schemas for chat and sessions."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.database.models import MessageRole

SESSION_ID_PATTERN = r"^[0-9a-f]{32}$"


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    message: str = Field(min_length=1, max_length=10000)  # real limit comes from settings

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The message is empty.")
        return value.strip()


class ChatSourceOut(BaseModel):
    ref: int  # the number the answer uses to cite this passage, e.g. [1]
    doc_id: str
    filename: str
    page: int | None
    chunk_index: int
    text: str
    score: float
    cited: bool  # True if the answer actually cites this passage


class ChatResponse(BaseModel):
    session_id: str
    message_id: int
    answer: str
    confident: bool  # False when the bot said it doesn't have enough information
    sources: list[ChatSourceOut]
    rewritten_query: str | None


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str | None
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _assume_utc(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: MessageRole
    content: str
    sources: list[dict[str, Any]] | None
    rewritten_query: str | None
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _assume_utc(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class MessageList(BaseModel):
    session_id: str
    items: list[MessageOut]
