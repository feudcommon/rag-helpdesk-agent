"""Text cleaning.

Raw extracted text is messy: PDFs hard-wrap lines mid-sentence, repeat headers/footers on
every page, split words with hyphens, and contain odd Unicode. Cleaning first makes chunks
read like real prose, which improves both embeddings and the answers the LLM can write.
"""

import re
import unicodedata

from app.ingestion.loaders import PageText

_BULLET = re.compile(r"^\s*([-•*▪●◦]|\d+[.)]|[a-zA-Z][.)])\s+")
_HYPHEN_BREAK = re.compile(r"([a-z])-\n([a-z])")


def clean_pages(pages: list[PageText], file_type: str) -> list[PageText]:
    """Clean every page and drop pages left empty."""
    if file_type == "pdf":
        pages = _strip_repeated_header_footer(pages)
    cleaned = [PageText(p.page, clean_text(p.text, unwrap_lines=file_type == "pdf")) for p in pages]
    return [p for p in cleaned if p.text]


def clean_text(text: str, *, unwrap_lines: bool = False) -> str:
    # NFKC folds ligatures ("ﬁ" -> "fi") and odd spaces into plain characters.
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "").replace("\u00ad", "")  # null bytes, soft hyphens
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # "config-\nuration" -> "configuration"
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    if unwrap_lines:
        text = _unwrap(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _unwrap(text: str) -> str:
    """Join hard-wrapped lines of a paragraph, but keep blank lines and list items."""
    out: list[str] = []
    for paragraph in text.split("\n\n"):
        lines = paragraph.split("\n")
        merged = lines[0]
        for line in lines[1:]:
            merged += ("\n" if _BULLET.match(line) else " ") + line
        out.append(merged)
    return "\n\n".join(out)


def _normalise_for_matching(line: str) -> str:
    """'Page 3 of 10' and 'Page 4 of 10' should count as the same repeated line."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _strip_repeated_header_footer(pages: list[PageText]) -> list[PageText]:
    """Remove lines that repeat in the first/last two lines of most pages."""
    if len(pages) < 3:
        return pages
    edge_lines: list[set[str]] = []
    for p in pages:
        lines = [ln for ln in p.text.split("\n") if ln.strip()]
        edge = lines[:2] + lines[-2:]
        edge_lines.append({_normalise_for_matching(ln) for ln in edge})

    counts: dict[str, int] = {}
    for edges in edge_lines:
        for key in edges:
            counts[key] = counts.get(key, 0) + 1
    threshold = max(3, int(0.6 * len(pages)))
    repeated = {key for key, n in counts.items() if n >= threshold and key}

    result: list[PageText] = []
    for p in pages:
        lines = p.text.split("\n")
        # Only strip from the edges, never from the middle of the page body.
        non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
        drop = {
            i
            for i in non_empty[:2] + non_empty[-2:]
            if _normalise_for_matching(lines[i]) in repeated
        }
        result.append(
            PageText(p.page, "\n".join(ln for i, ln in enumerate(lines) if i not in drop))
        )
    return result
