from app.retrieval.keyword import Bm25Index, KeywordSearcher, tokenize
from app.retrieval.types import Chunk
from app.retrieval.vector_store.chroma_store import ChromaVectorStore
from tests.fakes import HashingEmbedder


def chunk(i: int, text: str, doc: str = "d") -> Chunk:
    return Chunk(id=f"{doc}:{i}", doc_id=doc, filename=f"{doc}.txt", text=text, chunk_index=i)


# ---------- tokenizer ----------


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    assert tokenize("What does the Router do?") == ["router"]


def test_compound_codes_are_kept_whole_and_split() -> None:
    tokens = tokenize("Error ERR-4012 appeared")
    assert "err-4012" in tokens and "err" in tokens and "4012" in tokens


def test_phone_numbers_and_ips_keep_their_compound_form() -> None:
    assert "1-800-555-0142" in tokenize("call 1-800-555-0142")
    assert "192.168.1.1" in tokenize("open 192.168.1.1")


def test_simple_plural_stemming() -> None:
    assert tokenize("invoices") == tokenize("invoice") == ["invoice"]
    assert tokenize("policies") == ["policy"]
    assert tokenize("address") == ["address"]  # "ss" endings are left alone


def test_single_letters_are_dropped_but_numbers_kept() -> None:
    assert tokenize("a 14 b") == ["14"]


# ---------- BM25 ----------


def test_exact_code_finds_its_chunk_first() -> None:
    index = Bm25Index(
        [
            chunk(0, "Restart the router and wait three minutes for the lights."),
            chunk(1, "ERR-4012 means there is no WAN signal. Check the coaxial cable."),
            chunk(2, "Invoices are emailed monthly and the router rental is billed too."),
        ]
    )
    hits = index.search("what does ERR-4012 mean", top_k=3)
    assert hits[0].chunk.id == "d:1"
    assert hits[0].extra["bm25"] == hits[0].score > 0


def test_rare_words_outweigh_common_words() -> None:
    index = Bm25Index(
        [chunk(0, "router router router router"), chunk(1, "router zebra"), chunk(2, "router")]
    )
    assert index.search("router zebra", 3)[0].chunk.id == "d:1"


def test_chunks_without_any_query_word_are_not_returned() -> None:
    index = Bm25Index([chunk(0, "alpha beta"), chunk(1, "gamma delta")])
    assert [h.chunk.id for h in index.search("alpha", 5)] == ["d:0"]


def test_stopword_only_or_empty_queries_return_nothing() -> None:
    index = Bm25Index([chunk(0, "alpha beta")])
    assert index.search("what is the", 5) == []
    assert index.search("", 5) == []


def test_top_k_limits_results() -> None:
    index = Bm25Index([chunk(i, f"common word {i}") for i in range(10)])
    assert len(index.search("common", 3)) == 3


def test_empty_index_is_safe() -> None:
    index = Bm25Index([])
    assert len(index) == 0 and index.search("anything", 3) == []


def test_scores_are_never_negative_even_for_very_common_words() -> None:
    index = Bm25Index([chunk(i, "router setup") for i in range(5)])
    assert all(h.score >= 0 for h in index.search("router", 5))


# ---------- keeping the index in step with the store ----------


def test_searcher_picks_up_additions_and_deletions(vector_store: ChromaVectorStore) -> None:
    emb = HashingEmbedder()
    searcher = KeywordSearcher(vector_store)
    assert searcher.search("zebra", 3) == []

    first = [chunk(0, "the zebra crossing is ahead", doc="a")]
    vector_store.add_chunks(first, emb.embed_documents([c.text for c in first]))
    assert [h.chunk.doc_id for h in searcher.search("zebra", 3)] == ["a"]

    second = [chunk(0, "another zebra story", doc="b")]
    vector_store.add_chunks(second, emb.embed_documents([c.text for c in second]))
    assert {h.chunk.doc_id for h in searcher.search("zebra", 3)} == {"a", "b"}

    vector_store.delete_document("a")
    assert [h.chunk.doc_id for h in searcher.search("zebra", 3)] == ["b"]


def test_index_is_not_rebuilt_when_nothing_changed(vector_store: ChromaVectorStore) -> None:
    searcher = KeywordSearcher(vector_store)
    first = searcher.refresh()
    assert searcher.refresh() is first


def test_vector_store_generation_increases_on_every_change(vector_store: ChromaVectorStore) -> None:
    emb = HashingEmbedder()
    start = vector_store.generation
    c = [chunk(0, "text")]
    vector_store.add_chunks(c, emb.embed_documents(["text"]))
    after_add = vector_store.generation
    vector_store.delete_document("d")
    assert start < after_add < vector_store.generation
