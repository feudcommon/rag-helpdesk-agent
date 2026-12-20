from pathlib import Path

import pytest

from app.core.exceptions import IngestionError
from app.ingestion.chunker import Chunker
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.vector_store.chroma_store import ChromaVectorStore
from tests.fakes import ExplodingEmbedder, HashingEmbedder, make_docx, make_pdf

ROUTER = "To reset the router, hold the reset button for ten seconds until the lights blink. "
BILLING = (
    "Invoices are emailed on the first day of every month and payment is due in fourteen days. "
)


def test_txt_end_to_end_and_retrieval(
    pipeline: IngestionPipeline,
    vector_store: ChromaVectorStore,
    embedder: HashingEmbedder,
    tmp_path: Path,
) -> None:
    f = tmp_path / "faq.txt"
    f.write_text(ROUTER * 6 + "\n\n" + BILLING * 6)
    result = pipeline.process(f, "txt", "doc1", "faq.txt")
    assert result.chunk_count == vector_store.count() > 1
    assert result.page_count is None

    top = vector_store.search(embedder.embed_query("when are invoices emailed"), top_k=1)[0]
    assert "Invoices" in top.chunk.text and top.chunk.filename == "faq.txt"


def test_pdf_keeps_page_numbers_and_reports_page_count(
    pipeline: IngestionPipeline,
    vector_store: ChromaVectorStore,
    embedder: HashingEmbedder,
    tmp_path: Path,
) -> None:
    f = make_pdf([ROUTER * 3, BILLING * 3, ""], tmp_path / "manual.pdf")
    result = pipeline.process(f, "pdf", "doc1", "manual.pdf")
    assert result.page_count == 3  # includes the blank page
    top = vector_store.search(embedder.embed_query("invoices payment due"), top_k=1)[0]
    assert top.chunk.page == 2


def test_docx_ingests(
    pipeline: IngestionPipeline, vector_store: ChromaVectorStore, tmp_path: Path
) -> None:
    f = make_docx(
        tmp_path / "g.docx",
        [ROUTER, BILLING],
        table=[["Code", "Meaning"], ["ERR-4012", "No signal"]],
    )
    pipeline.process(f, "docx", "d", "g.docx")
    text = " ".join(c.text for c in vector_store.get_document_chunks("d"))
    assert "ERR-4012 | No signal" in text


def test_reindex_replaces_instead_of_duplicating(
    pipeline: IngestionPipeline, vector_store: ChromaVectorStore, tmp_path: Path
) -> None:
    f = tmp_path / "a.txt"
    f.write_text(ROUTER * 10)
    first = pipeline.process(f, "txt", "d", "a.txt").chunk_count
    pipeline.process(f, "txt", "d", "a.txt")
    assert vector_store.count() == first


def test_reindex_with_new_chunk_size_leaves_no_stale_chunks(
    embedder: HashingEmbedder, vector_store: ChromaVectorStore, tmp_path: Path
) -> None:
    f = tmp_path / "a.txt"
    f.write_text(ROUTER * 20)
    IngestionPipeline(embedder, vector_store, Chunker(150, 0, 10)).process(f, "txt", "d", "a.txt")
    many = vector_store.count()
    result = IngestionPipeline(embedder, vector_store, Chunker(1500, 0, 10)).process(
        f, "txt", "d", "a.txt"
    )
    assert vector_store.count() == result.chunk_count < many


def test_blank_pdf_is_rejected_with_ocr_hint(pipeline: IngestionPipeline, tmp_path: Path) -> None:
    f = make_pdf(["", ""], tmp_path / "scan.pdf")
    with pytest.raises(IngestionError, match="OCR"):
        pipeline.process(f, "pdf", "d", "scan.pdf")


def test_whitespace_only_txt_is_rejected(pipeline: IngestionPipeline, tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_text("   \n\n  ")
    with pytest.raises(IngestionError):
        pipeline.process(f, "txt", "d", "a.txt")


def test_embedding_failure_leaves_nothing_in_the_store(
    vector_store: ChromaVectorStore, chunker: Chunker, tmp_path: Path
) -> None:
    f = tmp_path / "a.txt"
    f.write_text(ROUTER * 10)
    broken = IngestionPipeline(ExplodingEmbedder(), vector_store, chunker)
    with pytest.raises(RuntimeError):
        broken.process(f, "txt", "d", "a.txt")
    assert vector_store.count() == 0
