"""Tests the real ChromaDB-backed store (persisted in a temp folder)."""

from pathlib import Path

from app.retrieval.types import Chunk
from app.retrieval.vector_store.chroma_store import ChromaVectorStore
from tests.fakes import HashingEmbedder

emb = HashingEmbedder()


def chunk(doc: str, i: int, text: str, page: int | None = None, name: str = "f.txt") -> Chunk:
    return Chunk(id=f"{doc}:{i}", doc_id=doc, filename=name, text=text, chunk_index=i, page=page)


def add(store: ChromaVectorStore, chunks: list[Chunk]) -> None:
    store.add_chunks(chunks, emb.embed_documents([c.text for c in chunks]))


def test_search_returns_most_similar_first_with_metadata(vector_store: ChromaVectorStore) -> None:
    add(
        vector_store,
        [
            chunk(
                "d1", 0, "reset the router by holding the reset button", page=3, name="guide.pdf"
            ),
            chunk("d1", 1, "invoices are emailed on the first day of each month", page=9),
            chunk("d2", 0, "the warranty covers hardware defects for two years"),
        ],
    )
    results = vector_store.search(emb.embed_query("how do I reset my router"), top_k=3)
    assert results[0].chunk.id == "d1:0"
    assert results[0].chunk.filename == "guide.pdf"
    assert results[0].chunk.page == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert 0.0 < scores[0] <= 1.0


def test_page_none_round_trips(vector_store: ChromaVectorStore) -> None:
    add(vector_store, [chunk("d1", 0, "no page here")])
    assert vector_store.get_document_chunks("d1")[0].page is None


def test_top_k_is_respected_and_capped_by_collection_size(vector_store: ChromaVectorStore) -> None:
    add(vector_store, [chunk("d", i, f"text number {i}") for i in range(5)])
    assert len(vector_store.search(emb.embed_query("text"), top_k=2)) == 2
    assert len(vector_store.search(emb.embed_query("text"), top_k=50)) == 5


def test_search_on_empty_store_returns_empty(vector_store: ChromaVectorStore) -> None:
    assert vector_store.search(emb.embed_query("anything"), top_k=5) == []


def test_delete_document_removes_only_that_document(vector_store: ChromaVectorStore) -> None:
    add(vector_store, [chunk("d1", 0, "first doc"), chunk("d2", 0, "second doc")])
    vector_store.delete_document("d1")
    assert vector_store.count() == 1
    assert vector_store.get_document_chunks("d1") == []
    assert vector_store.get_document_chunks("d2")[0].text == "second doc"


def test_delete_unknown_document_is_harmless(vector_store: ChromaVectorStore) -> None:
    vector_store.delete_document("ghost")


def test_adding_the_same_chunks_twice_does_not_duplicate(vector_store: ChromaVectorStore) -> None:
    chunks = [chunk("d1", 0, "same text"), chunk("d1", 1, "more text")]
    add(vector_store, chunks)
    add(vector_store, chunks)
    assert vector_store.count() == 2


def test_get_document_chunks_are_ordered(vector_store: ChromaVectorStore) -> None:
    add(vector_store, [chunk("d", i, f"chunk {i}") for i in (3, 0, 2, 1)])
    assert [c.chunk_index for c in vector_store.get_document_chunks("d")] == [0, 1, 2, 3]


def test_get_all_chunks_paginates_over_everything(vector_store: ChromaVectorStore) -> None:
    add(vector_store, [chunk("a", i, f"alpha {i}") for i in range(7)])
    add(vector_store, [chunk("b", i, f"beta {i}") for i in range(4)])
    assert len(vector_store.get_all_chunks()) == 11


def test_data_persists_across_store_instances(tmp_path: Path) -> None:
    path = tmp_path / "persist"
    first = ChromaVectorStore(persist_dir=path, collection_name="persist_test")
    add(first, [chunk("d", 0, "persisted text")])
    del first
    second = ChromaVectorStore(persist_dir=path, collection_name="persist_test")
    assert second.get_document_chunks("d")[0].text == "persisted text"
