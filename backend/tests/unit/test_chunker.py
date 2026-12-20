from app.ingestion.chunker import Chunker
from app.ingestion.loaders import PageText

SENTENCE = "The router has four ethernet ports and one WAN port. "


def make(size: int = 200, overlap: int = 30, min_chars: int = 10) -> Chunker:
    return Chunker(size, overlap, min_chars)


def test_chunks_respect_size_limit() -> None:
    chunks = make().split([PageText(None, SENTENCE * 40)], "d1", "a.txt")
    assert len(chunks) > 3
    assert all(len(c.text) <= 200 for c in chunks)


def test_ids_and_indexes_are_sequential_and_traceable() -> None:
    chunks = make().split([PageText(None, SENTENCE * 20)], "doc9", "guide.txt")
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert [c.id for c in chunks] == [f"doc9:{i}" for i in range(len(chunks))]
    assert {c.filename for c in chunks} == {"guide.txt"}
    assert {c.doc_id for c in chunks} == {"doc9"}


def test_page_numbers_are_preserved_per_chunk() -> None:
    pages = [
        PageText(1, SENTENCE * 10),
        PageText(2, "Page two content is about billing and invoices."),
    ]
    chunks = make().split(pages, "d", "a.pdf")
    assert chunks[-1].page == 2
    assert chunks[0].page == 1
    assert [c.page for c in chunks if "billing" in c.text] == [2]


def test_non_paged_documents_have_no_page() -> None:
    chunks = make().split([PageText(None, "Some text that is long enough to keep.")], "d", "a.txt")
    assert chunks[0].page is None


def test_neighbouring_chunks_overlap() -> None:
    words = " ".join(f"word{i}" for i in range(200))
    chunks = make(size=100, overlap=30).split([PageText(None, words)], "d", "a.txt")
    first_tail = chunks[0].text.split()[-1]
    assert first_tail in chunks[1].text


def test_prefers_paragraph_boundaries() -> None:
    text = ("A" * 80 + ".") + "\n\n" + ("B" * 80 + ".")
    chunks = make(size=100, overlap=0).split([PageText(None, text)], "d", "a.txt")
    assert len(chunks) == 2
    assert chunks[0].text.startswith("A") and chunks[1].text.startswith("B")


def test_tiny_fragments_are_dropped_when_other_chunks_exist() -> None:
    text = "x" * 99 + "\n\n" + "ok"  # 103 chars > 100, so "ok" becomes its own tiny chunk
    chunks = Chunker(100, 0, 30).split([PageText(None, text)], "d", "a.txt")
    assert [c.text for c in chunks] == ["x" * 99]


def test_a_tiny_document_is_still_kept() -> None:
    chunks = Chunker(200, 0, 30).split([PageText(None, "Short note")], "d", "a.txt")
    assert [c.text for c in chunks] == ["Short note"]


def test_sentences_keep_their_full_stop() -> None:
    chunks = make(size=60, overlap=0).split(
        [PageText(None, "First sentence is here. Second sentence is here. Third one here.")],
        "d",
        "a.txt",
    )
    assert all(not c.text.startswith(".") for c in chunks)
