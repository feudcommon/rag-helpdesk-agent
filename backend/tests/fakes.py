"""Test doubles and file factories."""

import math
import re
import zlib
from collections.abc import AsyncIterator
from pathlib import Path

from fpdf import FPDF

from app.core.exceptions import LLMUnavailableError
from app.generation.llm.base import ChatMessage, LLMProvider
from app.retrieval.embeddings.base import EmbeddingProvider
from app.retrieval.keyword import tokenize
from app.retrieval.rerankers.base import Reranker


class HashingEmbedder(EmbeddingProvider):
    """Deterministic bag-of-words embedder: words hash into buckets, then L2-normalise.

    Not semantic, but texts sharing words get high cosine similarity, which is enough to
    verify that the right chunk comes back from a real Chroma index.
    """

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim
        self.calls = 0

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(word.encode()) % self._dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class ExplodingEmbedder(HashingEmbedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("boom")


def make_pdf(pages: list[str], path: Path, header: str | None = None, footer: bool = False) -> Path:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=False)
    for number, text in enumerate(pages, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        if header:
            pdf.set_xy(10, 8)
            pdf.cell(0, 6, header)
        pdf.set_xy(10, 30)
        if text:
            pdf.multi_cell(0, 6, text)
        if footer:
            pdf.set_xy(10, 280)
            pdf.cell(0, 6, f"Page {number} of {len(pages)}")
    pdf.output(str(path))
    return path


def make_docx(path: Path, paragraphs: list[str], table: list[list[str]] | None = None) -> Path:
    from docx import Document

    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table:
        t = doc.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                t.cell(r, c).text = value
    doc.save(str(path))
    return path


class OverlapReranker(Reranker):
    """Scores a passage by the fraction of the query's words it contains (0 to 1)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, len(passages)))
        wanted = set(tokenize(query))
        if not wanted:
            return [0.0] * len(passages)
        return [len(wanted & set(tokenize(p))) / len(wanted) for p in passages]


class ScriptedLLM(LLMProvider):
    """An LLM whose behaviour is scripted: a fixed answer, queued rewrites, optional failures."""

    def __init__(self, answer: str = "Invoices are emailed monthly [1].") -> None:
        self.answer = answer
        self.rewrites: list[str] = []
        self.complete_calls: list[tuple[list[ChatMessage], float | None, int | None]] = []
        self.stream_calls: list[tuple[list[ChatMessage], int | None]] = []
        self.fail_complete = False
        self.fail_stream = False
        self.fail_midstream = False

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.complete_calls.append((messages, temperature, max_tokens))
        if self.fail_complete:
            raise LLMUnavailableError("The language model is down.")
        return self.rewrites.pop(0) if self.rewrites else ""

    async def stream(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        self.stream_calls.append((messages, max_tokens))
        if self.fail_stream:
            raise LLMUnavailableError("The language model is down.")
        words = self.answer.split(" ")
        for index, word in enumerate(words):
            if self.fail_midstream and index == 2:
                raise LLMUnavailableError("The connection to the language model dropped.")
            yield word + ("" if index == len(words) - 1 else " ")

    async def healthcheck(self) -> bool:
        return True
