"""Tests the real provider class against a fake HTTP server (httpx MockTransport)."""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from app.core.exceptions import LLMUnavailableError
from app.generation.llm.base import ChatMessage
from app.generation.llm.openai_compatible import OpenAICompatibleProvider


def make_provider(handler: httpx.MockTransport) -> OpenAICompatibleProvider:
    client = AsyncOpenAI(
        base_url="http://test/v1",
        api_key="x",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=handler),
    )
    return OpenAICompatibleProvider(
        base_url="http://test/v1",
        api_key="x",
        model="m",
        timeout=5,
        default_temperature=0.1,
        client=client,
    )


def completion_json(text: str) -> dict:  # type: ignore[type-arg]
    return {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
        ],
    }


async def test_complete_returns_text_and_sends_messages() -> None:
    seen: dict = {}  # type: ignore[type-arg]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=completion_json("hello"))

    provider = make_provider(httpx.MockTransport(handler))
    out = await provider.complete([ChatMessage("user", "hi")])
    assert out == "hello"
    assert seen["model"] == "m"
    assert seen["messages"] == [{"role": "user", "content": "hi"}]
    assert seen["temperature"] == 0.1


async def test_stream_yields_tokens() -> None:
    def sse(token: str) -> str:
        data = {
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
        }
        return f"data: {json.dumps(data)}\n\n"

    body = sse("Hel") + sse("lo") + "data: [DONE]\n\n"

    def handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    provider = make_provider(httpx.MockTransport(handler))
    tokens = [t async for t in provider.stream([ChatMessage("user", "hi")])]
    assert "".join(tokens) == "Hello"


async def test_connection_error_becomes_llm_unavailable() -> None:
    def handler(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    provider = make_provider(httpx.MockTransport(handler))
    with pytest.raises(LLMUnavailableError, match="Could not reach"):
        await provider.complete([ChatMessage("user", "hi")])


async def test_model_not_found_message() -> None:
    def handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    provider = make_provider(httpx.MockTransport(handler))
    with pytest.raises(LLMUnavailableError, match="was not found"):
        await provider.complete([ChatMessage("user", "hi")])


async def test_healthcheck_false_when_unreachable() -> None:
    def handler(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    provider = make_provider(httpx.MockTransport(handler))
    assert await provider.healthcheck() is False
