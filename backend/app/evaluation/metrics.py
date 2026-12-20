"""Retrieval-quality metrics.

hit@k  - for what share of questions does a correct chunk appear in the top k results?
MRR    - mean reciprocal rank: 1 if the correct chunk is first, 1/2 if second, ... averaged.
         It rewards putting the right chunk near the top, not merely somewhere in the list.

A "correct" chunk is defined per question: it comes from `expected_file` AND its text contains
`must_contain`. Matching on text (not chunk ids) keeps the eval set valid when chunking changes.
"""

import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from app.retrieval.types import RetrievedChunk


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    answerable: bool
    expected_file: str | None = None
    must_contain: str | None = None
    category: str | None = None


def load_eval_set(path: Path) -> list[EvalItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalItem(
            id=i["id"],
            question=i["question"],
            answerable=i["answerable"],
            expected_file=i.get("expected_file"),
            must_contain=i.get("must_contain"),
            category=i.get("category"),
        )
        for i in raw["items"]
    ]


def is_hit(item: EvalItem, chunk: RetrievedChunk) -> bool:
    if not item.answerable or item.expected_file is None or item.must_contain is None:
        return False
    return (
        chunk.chunk.filename == item.expected_file
        and item.must_contain.lower() in chunk.chunk.text.lower()
    )


def first_hit_rank(item: EvalItem, ranking: Sequence[RetrievedChunk]) -> int | None:
    """1-based position of the first correct chunk, or None if there isn't one."""
    for position, chunk in enumerate(ranking, start=1):
        if is_hit(item, chunk):
            return position
    return None


def correct_chunk_score(item: EvalItem, ranking: Sequence[RetrievedChunk]) -> float:
    """Best score given to a correct chunk (0.0 if it never made it into the ranking)."""
    scores = [c.score for c in ranking if is_hit(item, c)]
    return max(scores) if scores else 0.0


def hit_rate_at_k(ranks: Sequence[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mean_reciprocal_rank(ranks: Sequence[int | None], cutoff: int = 10) -> float:
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None and r <= cutoff) / len(ranks)


@dataclass(frozen=True)
class SweepRow:
    threshold: float
    answered_rate: float  # answerable questions whose CORRECT chunk clears the threshold
    refused_rate: float  # unanswerable questions correctly refused
    balanced_accuracy: float


def threshold_sweep(
    answerable_scores: Sequence[float],
    unanswerable_scores: Sequence[float],
    thresholds: Sequence[float],
) -> list[SweepRow]:
    rows = []
    for t in thresholds:
        answered = (
            sum(s >= t for s in answerable_scores) / len(answerable_scores)
            if answerable_scores
            else 0.0
        )
        refused = (
            sum(s < t for s in unanswerable_scores) / len(unanswerable_scores)
            if unanswerable_scores
            else 0.0
        )
        rows.append(SweepRow(t, answered, refused, (answered + refused) / 2))
    return rows


def recommend_threshold(rows: Sequence[SweepRow]) -> float | None:
    """The middle of the thresholds that tie for the best balanced accuracy."""
    if not rows:
        return None
    best = max(r.balanced_accuracy for r in rows)
    tied = [r.threshold for r in rows if abs(r.balanced_accuracy - best) < 1e-9]
    return float(statistics.median(tied))
