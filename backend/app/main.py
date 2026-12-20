"""FastAPI application factory."""

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.deps import get_document_service, get_retriever
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import get_logger, setup_logging
from app.core.middleware import RequestContextMiddleware

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    if settings.database_url.startswith("sqlite:///"):
        Path(settings.database_url.removeprefix("sqlite:///")).parent.mkdir(
            parents=True, exist_ok=True
        )
    if settings.run_startup_tasks:
        _run_startup_tasks()
    logger.info(
        "app_started",
        extra={"env": settings.app_env, "llm_model": settings.llm_model},
    )
    yield
    logger.info("app_stopped")


def _run_startup_tasks() -> None:
    """Housekeeping that needs the database and models; skipped in tests."""
    try:
        recovered = get_document_service().recover_interrupted()
        if recovered:
            logger.warning("recovered_interrupted_documents", extra={"count": recovered})
    except Exception:
        logger.exception("startup_recovery_failed (did you run `alembic upgrade head`?)")

    def _warm_up() -> None:
        try:
            get_retriever().warm_up()  # loads both models and builds the keyword index
        except Exception:
            logger.error("embedding_warmup_failed")

    # Load the model in a background thread so the server starts accepting requests at once.
    threading.Thread(target=_warm_up, daemon=True, name="embedding-warmup").start()


def _error_body(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=_error_body(exc.code, exc.message))

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(status_code=exc.status_code, content=_error_body(code, str(exc.detail)))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        reason = first.get("msg", "invalid request")
        message = f"{location}: {reason}" if location else "Invalid request."
        return JSONResponse(status_code=422, content=_error_body("validation_failed", message))

    @app.exception_handler(Exception)
    async def handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_exception", extra={"error_type": type(exc).__name__})
        return JSONResponse(
            status_code=500,
            content=_error_body("internal_error", "An unexpected error occurred."),
        )

    app.include_router(api_router, prefix="/api/v1")
    return app


app = create_app()
