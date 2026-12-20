"""Shared API response schemas."""

from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: str
    database: str
    app_env: str


class LLMHealthResponse(BaseModel):
    status: str
    model: str
    base_url: str
