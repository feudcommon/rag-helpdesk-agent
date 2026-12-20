"""Runs the evaluation set through a Retriever and summarises the results."""

import statistics
from dataclasses import dataclass, field
from typing import Protocol

from app.evaluation.metrics import (
    EvalItem,
    SweepRow,
    correct_chunk_score,
    first_hit_rank,
    hit_rate_at_k,
    mean_reciprocal_rank,
    recommend_threshold,
    threshold_sweep,
)
from app.retrieval.retriever import RetrievalResult

STAGES = ("dense", "keyword", "fused", "reranked")
STAGE_LABELS = {
    "dense": "semantic search only",
    "keyword": "keyword (BM25) only",
    "fused": "hybrid (semantic + keyword)",
    "reranked": "hybrid + reranker",
}


class SupportsRetrieve(Protocol):
    @property
    def threshold(self) -> float: ...

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult: ...


@dataclass
class StageMetrics:
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float


@dataclass
class EvalReport:
    n_answerable: int
    n_unanswerable: int
    stages: dict[str, StageMetrics]
    reranked_hit3_by_category: dict[str, float]
    answerable_scores: list[float]  # score of the correct chunk (0 if not retrieved)
    unanswerable_scores: list[float]  # best score of any chunk
    sweep: list[SweepRow]
    recommended_threshold: float | None
    current_threshold: float
    current_answered_rate: float
    current_refused_rate: float
    misses: list[dict[str, str]] = field(default_factory=list)


def evaluate(retriever: SupportsRetrieve, items: list[EvalItem]) -> EvalReport:
    answerable = [i for i in items if i.answerable]
    unanswerable = [i for i in items if not i.answerable]

    ranks: dict[str, list[int | None]] = {stage: [] for stage in STAGES}
    answerable_scores: list[float] = []
    by_category: dict[str, list[int | None]] = {}
    misses: list[dict[str, str]] = []

    for item in answerable:
        result = retriever.retrieve(item.question, top_k=10)
        for stage in STAGES:
            ranks[stage].append(first_hit_rank(item, result.stages[stage]))
        reranked_rank = ranks["reranked"][-1]
        by_category.setdefault(item.category or "other", []).append(reranked_rank)
        answerable_scores.append(correct_chunk_score(item, result.stages["reranked"]))
        if reranked_rank is None or reranked_rank > 3:
            top = result.stages["reranked"][0] if result.stages["reranked"] else None
            misses.append(
                {
                    "id": item.id,
                    "question": item.question,
                    "expected": f"{item.expected_file}: ...{item.must_contain}...",
                    "got": (
                        f"{top.chunk.filename}: {top.chunk.text[:80]!r}" if top else "(no results)"
                    ),
                }
            )

    unanswerable_scores = [
        (r.top_score or 0.0)
        for r in (retriever.retrieve(i.question, top_k=10) for i in unanswerable)
    ]

    thresholds = [round(t / 100, 2) for t in range(1, 100)]
    sweep = threshold_sweep(answerable_scores, unanswerable_scores, thresholds)
    current = threshold_sweep(answerable_scores, unanswerable_scores, [retriever.threshold])[0]

    return EvalReport(
        n_answerable=len(answerable),
        n_unanswerable=len(unanswerable),
        stages={
            stage: StageMetrics(
                hit_rate_at_k(r, 1),
                hit_rate_at_k(r, 3),
                hit_rate_at_k(r, 5),
                mean_reciprocal_rank(r),
            )
            for stage, r in ranks.items()
        },
        reranked_hit3_by_category={c: hit_rate_at_k(r, 3) for c, r in sorted(by_category.items())},
        answerable_scores=answerable_scores,
        unanswerable_scores=unanswerable_scores,
        sweep=sweep,
        recommended_threshold=recommend_threshold(sweep),
        current_threshold=retriever.threshold,
        current_answered_rate=current.answered_rate,
        current_refused_rate=current.refused_rate,
        misses=misses,
    )


def _spread(values: list[float]) -> str:
    if not values:
        return "n/a"
    return f"min {min(values):.2f} | median {statistics.median(values):.2f} | max {max(values):.2f}"


def format_report(report: EvalReport) -> str:
    out = [
        f"Questions: {report.n_answerable} answerable, {report.n_unanswerable} unanswerable",
        "",
        "1) HOW GOOD IS EACH RETRIEVAL STRATEGY?  (higher is better)",
        f"{'strategy':32s} {'hit@1':>6s} {'hit@3':>6s} {'hit@5':>6s} {'MRR':>6s}",
    ]
    for stage in STAGES:
        m = report.stages[stage]
        label = STAGE_LABELS[stage]
        out.append(
            f"{label:32s} {m.hit_at_1:6.2f} {m.hit_at_3:6.2f} {m.hit_at_5:6.2f} {m.mrr:6.2f}"
        )
    out += ["", "   hit@3 of the final pipeline by question type:"]
    out += [f"   {cat:12s} {rate:.2f}" for cat, rate in report.reranked_hit3_by_category.items()]
    out += [
        "",
        "2) CAN THE CONFIDENCE GATE TELL ANSWERABLE FROM UNANSWERABLE QUESTIONS?",
        "   reranker score of the correct chunk (answerable):   "
        + _spread(report.answerable_scores),
        "   reranker score of the best chunk (unanswerable):    "
        + _spread(report.unanswerable_scores),
        "",
        f"{'threshold':>10s} {'answered':>9s} {'refused':>9s} {'balanced':>9s}",
    ]
    for row in report.sweep:
        if round(row.threshold * 100) % 5 == 0 or row.threshold == report.recommended_threshold:
            out.append(
                f"{row.threshold:10.2f} {row.answered_rate:9.2f} "
                f"{row.refused_rate:9.2f} {row.balanced_accuracy:9.2f}"
            )
    out += [
        "",
        f"   current RERANK_THRESHOLD = {report.current_threshold:.2f}: answers "
        f"{report.current_answered_rate:.0%} of answerable questions, refuses "
        f"{report.current_refused_rate:.0%} of unanswerable ones",
        f"   recommended RERANK_THRESHOLD = {report.recommended_threshold}",
    ]
    if report.misses:
        out += ["", f"3) ANSWERABLE QUESTIONS NOT IN THE TOP 3 ({len(report.misses)})"]
        for miss in report.misses:
            out += [
                f"   [{miss['id']}] {miss['question']}",
                f"       expected: {miss['expected']}",
                f"       got:      {miss['got']}",
            ]
    return "\n".join(out)
