"""Tests the real CrossEncoderReranker wrapper with a stand-in for the neural model."""

import math
from typing import Any

from app.retrieval.rerankers.cross_encoder import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self, logits: list[float]) -> None:
        self.logits = logits
        self.seen: dict[str, Any] = {}

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> list[float]:
        self.seen = {"pairs": pairs, **kwargs}
        return self.logits


def make(model: FakeCrossEncoder) -> CrossEncoderReranker:
    reranker = CrossEncoderReranker("fake", batch_size=4)
    reranker._model = model
    reranker._identity = "IDENTITY"
    return reranker


def test_raw_scores_are_converted_to_probabilities() -> None:
    scores = make(FakeCrossEncoder([0.0, 4.0, -4.0])).score("q", ["a", "b", "c"])
    assert scores[0] == 0.5
    assert abs(scores[1] - 1 / (1 + math.exp(-4))) < 1e-9
    assert scores[1] > 0.98 and scores[2] < 0.02


def test_every_passage_is_paired_with_the_query_and_raw_scores_requested() -> None:
    model = FakeCrossEncoder([1.0, 2.0])
    make(model).score("my question", ["p1", "p2"])
    assert model.seen["pairs"] == [("my question", "p1"), ("my question", "p2")]
    assert model.seen["activation_fn"] == "IDENTITY"
    assert model.seen["batch_size"] == 4


def test_extreme_logits_do_not_overflow() -> None:
    scores = make(FakeCrossEncoder([1e6, -1e6])).score("q", ["a", "b"])
    assert scores[0] > 0.999999
    assert scores[1] < 1e-6


def test_no_passages_means_no_model_call() -> None:
    model = FakeCrossEncoder([])
    assert make(model).score("q", []) == []
    assert model.seen == {}
