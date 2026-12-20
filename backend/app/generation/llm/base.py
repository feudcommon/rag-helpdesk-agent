"""LLM provider interface.

The rest of the app depends ONLY on this abstract class, never on a specific vendor.
To support a new provider (e.g. Anthropic's native API), write one new subclass and
register it in `factory.py`. No other code changes.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


class LLMProvider(ABC):
    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Return the full response text."""

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Yield the response incrementally, token by token."""

    @abstractmethod
    async def healthcheck(self) -> bool:
        """True if the provider is reachable."""
