"""Guards the bundled sample documents: they must ingest cleanly in every supported format."""

from pathlib import Path

import pytest

from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.vector_store.chroma_store import ChromaVectorStore

SAMPLES = Path(__file__).resolve().parents[3] / "data" / "sample_documents"


@pytest.mark.parametrize(
    "name",
    ["novanet_faq.txt", "novanet_router_troubleshooting.docx", "novanet_customer_policies.pdf"],
)
def test_sample_ingests(
    pipeline: IngestionPipeline, vector_store: ChromaVectorStore, name: str
) -> None:
    path = SAMPLES / name
    result = pipeline.process(path, path.suffix.lstrip("."), path.stem, name)
    chunks = vector_store.get_document_chunks(path.stem)
    assert result.chunk_count == len(chunks) >= 3
    assert all(len(c.text) <= 300 for c in chunks)  # fixture chunker uses size 300


def test_pdf_sample_has_page_numbers_and_no_header_or_footer(
    pipeline: IngestionPipeline, vector_store: ChromaVectorStore
) -> None:
    path = SAMPLES / "novanet_customer_policies.pdf"
    pipeline.process(path, "pdf", "pol", path.name)
    chunks = vector_store.get_document_chunks("pol")
    assert {c.page for c in chunks} == {1, 2, 3}
    text = " ".join(c.text for c in chunks)
    assert "Version 3.2" not in text and "Page 1 of 3" not in text


def test_docx_sample_keeps_error_code_table_rows(
    pipeline: IngestionPipeline, vector_store: ChromaVectorStore
) -> None:
    path = SAMPLES / "novanet_router_troubleshooting.docx"
    pipeline.process(path, "docx", "guide", path.name)
    text = " ".join(c.text for c in vector_store.get_document_chunks("guide"))
    assert "ERR-4012 | No WAN signal" in text
