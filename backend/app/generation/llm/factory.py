"""Builds the configured LLM provider. Cached so one client is shared app-wide."""

from functools import lru_cache

from app.core.config import get_settings
from app.generation.llm.base import LLMProvider
from app.generation.llm.openai_compatible import OpenAICompatibleProvider


@lru_cache
def get_llm_provider() -> LLMProvider:
    s = get_settings()
    return OpenAICompatibleProvider(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        model=s.llm_model,
        timeout=s.llm_timeout_seconds,
        default_temperature=s.llm_temperature,
    )
