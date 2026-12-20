"""Chunking: split cleaned pages into overlapping pieces of roughly `chunk_size` characters.

We split page by page so every chunk keeps an accurate page number for citations.
LangChain's RecursiveCharacterTextSplitter does the splitting: it tries to break on
paragraph boundaries first, then lines, then sentences, then words, so chunks end at
natural places instead of mid-sentence.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.loaders import PageText
from app.retrieval.types import Chunk


class Chunker:
    def __init__(self, chunk_size: int, chunk_overlap: int, min_chars: int) -> None:
        self._min_chars = min_chars
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            keep_separator="end",  # keep the full stop with its sentence
            length_function=len,
        )

    def split(self, pages: list[PageText], doc_id: str, filename: str) -> list[Chunk]:
        pieces: list[tuple[int | None, str]] = []
        for page in pages:
            for text in self._splitter.split_text(page.text):
                text = text.strip()
                if text:
                    pieces.append((page.page, text))

        # Drop tiny fragments (stray headings, page numbers) unless that would drop everything.
        kept = [piece for piece in pieces if len(piece[1]) >= self._min_chars] or pieces

        return [
            Chunk(
                id=f"{doc_id}:{index}",
                doc_id=doc_id,
                filename=filename,
                text=text,
                chunk_index=index,
                page=page,
            )
            for index, (page, text) in enumerate(kept)
        ]
