"""LLM provider for any OpenAI-compatible chat API.

Works unchanged with Ollama, Groq, OpenAI, Gemini's OpenAI endpoint, vLLM, LM Studio...
Only `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` differ between them.
"""

from collections.abc import AsyncIterator
from typing import cast

import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from app.core.exceptions import LLMUnavailableError
from app.core.logging import get_logger
from app.generation.llm.base import ChatMessage, LLMProvider

logger = get_logger(__name__)


class OpenAICompatibleProvider(LLMProvider):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        default_temperature: float,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._model = model
        self._default_temperature = default_temperature
        # `max_retries=1`: one quick retry for transient errors (e.g. free-tier rate limits).
        self._client = client or AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1
        )

    @staticmethod
    def _to_payload(messages: list[ChatMessage]) -> list[ChatCompletionMessageParam]:
        return cast(
            list[ChatCompletionMessageParam],
            [{"role": m.role, "content": m.content} for m in messages],
        )

    def _translate(self, exc: Exception) -> LLMUnavailableError:
        if isinstance(exc, openai.APIConnectionError | openai.APITimeoutError):
            msg = "Could not reach the language model. Is the LLM server running?"
        elif isinstance(exc, openai.AuthenticationError):
            msg = "The language model rejected the API key. Check LLM_API_KEY."
        elif isinstance(exc, openai.RateLimitError):
            msg = "The language model is rate limited. Please try again shortly."
        elif isinstance(exc, openai.NotFoundError):
            msg = f"Model '{self._model}' was not found on the LLM server."
        else:
            msg = "The language model returned an error."
        logger.error("llm_error", extra={"error_type": type(exc).__name__, "detail": str(exc)})
        return LLMUnavailableError(msg)

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=self._to_payload(messages),
                temperature=self._default_temperature if temperature is None else temperature,
                max_tokens=max_tokens,
            )
        except openai.OpenAIError as exc:
            raise self._translate(exc) from exc
        return response.choices[0].message.content or ""

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=self._to_payload(messages),
                temperature=self._default_temperature if temperature is None else temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except openai.OpenAIError as exc:
            raise self._translate(exc) from exc

    async def healthcheck(self) -> bool:
        try:
            await self._client.models.list()
        except openai.OpenAIError:
            return False
        return True
