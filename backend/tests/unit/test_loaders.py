from pathlib import Path

import pytest

from app.core.exceptions import IngestionError
from app.ingestion.loaders import load_document
from tests.fakes import make_docx, make_pdf


def test_txt_utf8(tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_text("Café policy", encoding="utf-8")
    assert load_document(f, "txt")[0].text == "Café policy"


def test_txt_cp1252_fallback(tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_bytes("Café".encode("cp1252"))
    assert load_document(f, "txt")[0].text == "Café"


def test_txt_utf8_bom_is_stripped(tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_bytes(b"\xef\xbb\xbfHello")
    assert load_document(f, "txt")[0].text == "Hello"


def test_pdf_returns_one_entry_per_page_with_numbers(tmp_path: Path) -> None:
    f = make_pdf(["Alpha page text.", "Beta page text.", "Gamma page text."], tmp_path / "a.pdf")
    pages = load_document(f, "pdf")
    assert [p.page for p in pages] == [1, 2, 3]
    assert "Beta" in pages[1].text


def test_pdf_blank_page_yields_empty_text(tmp_path: Path) -> None:
    f = make_pdf(["Has text.", ""], tmp_path / "a.pdf")
    pages = load_document(f, "pdf")
    assert pages[1].text.strip() == ""


def test_corrupt_pdf_raises_ingestion_error(tmp_path: Path) -> None:
    f = tmp_path / "bad.pdf"
    f.write_bytes(b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(IngestionError, match="could not be read"):
        load_document(f, "pdf")


def test_docx_paragraphs_and_tables_in_order(tmp_path: Path) -> None:
    f = make_docx(
        tmp_path / "a.docx",
        ["Intro paragraph.", "Second paragraph."],
        table=[["LED", "Meaning"], ["Red", "No signal"]],
    )
    pages = load_document(f, "docx")
    assert len(pages) == 1 and pages[0].page is None
    text = pages[0].text
    assert text.index("Intro") < text.index("Second")
    assert "LED | Meaning" in text and "Red | No signal" in text


def test_corrupt_docx_raises_ingestion_error(tmp_path: Path) -> None:
    f = tmp_path / "bad.docx"
    f.write_bytes(b"PK this is not a zip")
    with pytest.raises(IngestionError, match="could not be read"):
        load_document(f, "docx")


def test_unsupported_type(tmp_path: Path) -> None:
    f = tmp_path / "a.xyz"
    f.write_text("x")
    with pytest.raises(IngestionError, match="Unsupported"):
        load_document(f, "xyz")
