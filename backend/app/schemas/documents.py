"""API schemas for the knowledge-base endpoints."""

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, field_validator

from app.database.models import DocumentStatus


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    file_type: str
    size_bytes: int
    status: DocumentStatus
    chunk_count: int
    page_count: int | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at")
    @classmethod
    def _assume_utc(cls, value: datetime) -> datetime:
        # SQLite returns naive datetimes; everything we store is UTC, so say so explicitly.
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class DocumentList(BaseModel):
    items: list[DocumentOut]
    total: int


class ChunkOut(BaseModel):
    chunk_index: int
    page: int | None
    text: str


class ChunkPage(BaseModel):
    doc_id: str
    filename: str
    total: int
    offset: int
    limit: int
    items: list[ChunkOut]
