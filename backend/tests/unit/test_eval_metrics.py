import pytest

from app.evaluation.metrics import (
    EvalItem,
    correct_chunk_score,
    first_hit_rank,
    hit_rate_at_k,
    is_hit,
    mean_reciprocal_rank,
    recommend_threshold,
    threshold_sweep,
)
from app.retrieval.types import Chunk, RetrievedChunk

ITEM = EvalItem("a1", "q?", True, expected_file="faq.txt", must_contain="30 minutes")


def rc(text: str, filename: str = "faq.txt", score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(Chunk("x:0", "x", filename, text, 0), score)


def test_hit_needs_right_file_and_text_case_insensitively() -> None:
    assert is_hit(ITEM, rc("The link expires after 30 MINUTES."))
    assert not is_hit(ITEM, rc("The link expires after 30 minutes.", filename="other.txt"))
    assert not is_hit(ITEM, rc("The link never expires."))


def test_unanswerable_items_never_hit() -> None:
    assert not is_hit(EvalItem("u1", "q?", False), rc("anything"))


def test_first_hit_rank_is_one_based() -> None:
    ranking = [rc("nope"), rc("also no"), rc("30 minutes yes")]
    assert first_hit_rank(ITEM, ranking) == 3
    assert first_hit_rank(ITEM, ranking[:2]) is None


def test_correct_chunk_score_takes_the_best_correct_chunk() -> None:
    ranking = [rc("nope", score=0.9), rc("30 minutes a", score=0.4), rc("30 minutes b", score=0.7)]
    assert correct_chunk_score(ITEM, ranking) == 0.7
    assert correct_chunk_score(ITEM, [rc("nope")]) == 0.0


def test_hit_rate_and_mrr() -> None:
    ranks = [1, 2, None, 4]
    assert hit_rate_at_k(ranks, 1) == 0.25
    assert hit_rate_at_k(ranks, 3) == 0.5
    assert hit_rate_at_k(ranks, 5) == 0.75
    assert abs(mean_reciprocal_rank(ranks) - (1 + 0.5 + 0 + 0.25) / 4) < 1e-9
    assert mean_reciprocal_rank([5], cutoff=3) == 0.0


def test_empty_inputs_do_not_divide_by_zero() -> None:
    assert hit_rate_at_k([], 3) == 0.0 and mean_reciprocal_rank([]) == 0.0
    assert threshold_sweep([], [], [0.5])[0].balanced_accuracy == 0.0
    assert recommend_threshold([]) is None


def test_threshold_sweep_counts() -> None:
    answerable = [0.9, 0.8, 0.3]  # correct chunk scores
    unanswerable = [0.1, 0.4]  # best-chunk scores of unanswerable questions
    low, mid, high = threshold_sweep(answerable, unanswerable, [0.2, 0.5, 0.95])
    assert (low.answered_rate, low.refused_rate) == (1.0, 0.5)
    assert (mid.answered_rate, mid.refused_rate) == (2 / 3, 1.0)
    assert (high.answered_rate, high.refused_rate) == (0.0, 1.0)


def test_threshold_boundary_counts_as_answered_not_refused() -> None:
    row = threshold_sweep([0.5], [0.5], [0.5])[0]
    assert row.answered_rate == 1.0 and row.refused_rate == 0.0


def test_recommendation_is_the_middle_of_the_best_plateau() -> None:
    answerable = [0.9, 0.85, 0.8]
    unanswerable = [0.1, 0.2, 0.3]
    rows = threshold_sweep(answerable, unanswerable, [round(t / 100, 2) for t in range(1, 100)])
    # Perfect separation for every threshold from 0.31 to 0.80 (50 values); the middle is 0.555.
    assert recommend_threshold(rows) == pytest.approx(0.555)
