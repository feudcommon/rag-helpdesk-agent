"""Aggregates all v1 routers. New routers (chat, documents) are added here."""

from fastapi import APIRouter

from app.api.v1 import chat, documents, health, search, sessions

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(documents.router)
api_router.include_router(search.router)
api_router.include_router(chat.router)
api_router.include_router(sessions.router)
