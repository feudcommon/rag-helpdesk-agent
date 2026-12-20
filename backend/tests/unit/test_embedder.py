"""Tests the real SentenceTransformerEmbedder wrapper using a stand-in for the neural model."""

import logging
from typing import Any

from app.core.logging import setup_logging
from app.retrieval.embeddings.sentence_transformer import SentenceTransformerEmbedder


class FakeModel:
    def __init__(self) -> None:
        self.encoded: list[Any] = []

    def encode(self, texts: Any, **kwargs: Any) -> Any:
        self.encoded.append((texts, kwargs))
        return [[0.5, 0.5]] * len(texts) if isinstance(texts, list) else [0.5, 0.5]


def make(model: Any, instruction: str = "") -> SentenceTransformerEmbedder:
    embedder = SentenceTransformerEmbedder("fake", query_instruction=instruction, batch_size=8)
    embedder._model = model  # skip the real download
    return embedder


def test_query_gets_the_instruction_prefix_but_documents_do_not() -> None:
    model = FakeModel()
    embedder = make(model, instruction="Search: ")
    embedder.embed_query("reset router")
    embedder.embed_documents(["chunk one", "chunk two"])
    assert model.encoded[0][0] == "Search: reset router"
    assert model.encoded[1][0] == ["chunk one", "chunk two"]


def test_vectors_are_normalised_and_batched() -> None:
    model = FakeModel()
    make(model).embed_documents(["a", "b"])
    kwargs = model.encoded[0][1]
    assert kwargs["normalize_embeddings"] is True and kwargs["batch_size"] == 8


def test_embedding_nothing_returns_nothing() -> None:
    model = FakeModel()
    assert make(model).embed_documents([]) == []
    assert model.encoded == []


def test_dimension_supports_both_old_and_new_method_names() -> None:
    class Old(FakeModel):
        def get_sentence_embedding_dimension(self) -> int:
            return 384

    class New(FakeModel):
        def get_embedding_dimension(self) -> int:
            return 768

    assert make(Old()).dimension == 384
    assert make(New()).dimension == 768


def test_noisy_library_loggers_are_silenced() -> None:
    setup_logging("INFO")
    for name in ("httpx2", "huggingface_hub", "torch"):
        assert logging.getLogger(name).level == logging.WARNING
