"""Health endpoints: liveness/database check and an LLM reachability check."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.generation.llm.base import LLMProvider
from app.generation.llm.factory import get_llm_provider
from app.schemas.common import HealthResponse, LLMHealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    try:
        db.execute(text("SELECT 1"))
        db_status = "ok"
    except SQLAlchemyError:
        db_status = "unavailable"
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        database=db_status,
        app_env=settings.app_env,
    )


@router.get("/health/llm", response_model=LLMHealthResponse)
async def health_llm(
    llm: Annotated[LLMProvider, Depends(get_llm_provider)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> LLMHealthResponse:
    reachable = await llm.healthcheck()
    return LLMHealthResponse(
        status="ok" if reachable else "unreachable",
        model=settings.llm_model,
        base_url=settings.llm_base_url,
    )
