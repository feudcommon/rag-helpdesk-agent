"""Chooses which parts of a conversation are sent to the LLM.

Sending the whole conversation is wasteful (cost, latency, a small context window) and harmful:
old topics distract the model. We keep only what a follow-up question needs:
  1. the last few messages (a sliding window),
  2. with old answers shortened and their [n] citation numbers removed (those numbers referred
     to passages from a previous question and would be misleading now),
  3. trimmed from the oldest end until a character budget is met,
  4. always starting with a user message.
"""

from collections.abc import Sequence
from typing import Literal, cast

from app.generation.citations import strip_citations
from app.generation.llm.base import ChatMessage


class HistoryManager:
    def __init__(self, max_messages: int, max_chars: int, assistant_max_chars: int) -> None:
        self.max_messages = max_messages
        self._max_chars = max_chars
        self._assistant_max_chars = assistant_max_chars

    def build(self, turns: Sequence[tuple[str, str]]) -> list[ChatMessage]:
        if self.max_messages <= 0:
            return []
        prepared: list[ChatMessage] = []
        for role, content in list(turns)[-self.max_messages :]:
            text = strip_citations(content).strip()
            if role == "assistant" and len(text) > self._assistant_max_chars:
                text = text[: self._assistant_max_chars].rstrip() + "…"
            prepared.append(ChatMessage(cast(Literal["user", "assistant"], role), text))

        while prepared and (
            prepared[0].role != "user" or sum(len(m.content) for m in prepared) > self._max_chars
        ):
            prepared.pop(0)
        return prepared
