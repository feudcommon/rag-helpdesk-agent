"""Document loaders: turn a file on disk into a list of `PageText`.

PDFs yield one entry per real page (so citations can say "page 7"). TXT and DOCX have no
reliable page concept, so they yield a single entry with `page=None`.
"""

from dataclasses import dataclass
from pathlib import Path

from app.core.exceptions import IngestionError
from app.core.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_TYPES = ("pdf", "txt", "docx")


@dataclass(frozen=True)
class PageText:
    page: int | None  # 1-based for PDFs, None otherwise
    text: str


def load_document(path: Path, file_type: str) -> list[PageText]:
    loaders = {"pdf": _load_pdf, "txt": _load_txt, "docx": _load_docx}
    try:
        loader = loaders[file_type]
    except KeyError:
        raise IngestionError(f"Unsupported file type: {file_type}") from None
    return loader(path)


def _load_txt(path: Path) -> list[PageText]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return [PageText(page=None, text=raw.decode(encoding))]
        except UnicodeDecodeError:
            continue
    return [PageText(page=None, text=raw.decode("utf-8", errors="replace"))]


def _load_pdf(path: Path) -> list[PageText]:
    from pypdf import PdfReader  # imported lazily: keeps app start-up fast

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestionError("The PDF is password-protected and cannot be read.")
        pages: list[PageText] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:  # one bad page should not sink the whole document
                logger.warning("pdf_page_unreadable", extra={"page": number, "file": path.name})
                text = ""
            pages.append(PageText(page=number, text=text))
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError("The PDF could not be read. It may be corrupted.") from exc
    return pages


def _load_docx(path: Path) -> list[PageText]:
    from docx import Document as DocxDocument
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = DocxDocument(str(path))
        blocks: list[str] = []
        # iter_inner_content() yields paragraphs and tables in true document order.
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                if item.text.strip():
                    blocks.append(item.text)
            elif isinstance(item, Table):
                rows = []
                for row in item.rows:
                    cells: list[str] = []
                    for cell in row.cells:
                        text = cell.text.strip()
                        if text and (not cells or cells[-1] != text):  # merged cells repeat
                            cells.append(text)
                    if cells:
                        rows.append(" | ".join(cells))
                if rows:
                    blocks.append("\n".join(rows))
    except Exception as exc:
        raise IngestionError("The DOCX file could not be read. It may be corrupted.") from exc
    return [PageText(page=None, text="\n\n".join(blocks))]
