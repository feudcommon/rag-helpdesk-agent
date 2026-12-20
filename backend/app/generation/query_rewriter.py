"""Query rewriting: turn a follow-up into a standalone search query.

"What if that doesn't work?" means nothing to a search index. Before retrieval we ask the LLM to
restate it using the conversation ("What should I do if resetting the router doesn't fix the
problem?"). Two safeguards keep this from making things worse:

  * It is skipped when unnecessary (no history, or the question already stands alone), which
    saves a slow LLM call.
  * It can never break chat: if the LLM fails or returns something odd, we use the original.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.core.exceptions import AppError
from app.core.logging import get_logger
from app.generation.llm.base import ChatMessage, LLMProvider
from app.generation.prompts import build_rewrite_messages

logger = get_logger(__name__)

_REFERENCE_WORDS = frozenset(
    "it its that this those these they them their there one ones he she him her also again "  # noqa: SIM905
    "another same other former latter above previous instead".split()
)
_LEADING_CONNECTORS = ("and ", "but ", "so ", "or ", "then ", "what about", "how about", "what if")
_MAX_REWRITE_CHARS = 300


def needs_rewrite(question: str) -> bool:
    """Cheap check for questions that depend on earlier conversation."""
    text = question.lower().strip()
    words = re.findall(r"[a-z']+", text)
    if len(words) <= 4:
        return True
    if text.startswith(_LEADING_CONNECTORS):
        return True
    return any(word in _REFERENCE_WORDS for word in words)


@dataclass(frozen=True)
class RewriteResult:
    query: str  # what to search for
    changed: bool  # True if it differs from the user's original wording


class QueryRewriter:
    def __init__(self, llm: LLMProvider, max_tokens: int = 80) -> None:
        self._llm = llm
        self._max_tokens = max_tokens

    async def rewrite(self, question: str, history: Sequence[ChatMessage]) -> RewriteResult:
        unchanged = RewriteResult(question, False)
        if not history or not needs_rewrite(question):
            return unchanged
        try:
            raw = await self._llm.complete(
                build_rewrite_messages(history, question),
                temperature=0.0,
                max_tokens=self._max_tokens,
            )
        except AppError:
            logger.warning("query_rewrite_failed_using_original")
            return unchanged

        rewritten = self._clean(raw)
        if rewritten is None:
            logger.warning("query_rewrite_unusable_using_original")
            return unchanged
        logger.info(
            "query_rewritten", extra={"original": question[:200], "rewritten": rewritten[:200]}
        )
        return RewriteResult(rewritten, rewritten.lower() != question.lower().strip())

    @staticmethod
    def _clean(raw: str) -> str | None:
        lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
        if not lines:
            return None
        text = re.sub(
            r"^(standalone question|rewritten question|question)\s*:\s*", "", lines[0], flags=re.I
        )
        text = text.strip().strip("\"'`")
        if not text or len(text) > _MAX_REWRITE_CHARS:
            return None
        return text
