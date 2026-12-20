"""Answer-level evaluation: runs the full chat pipeline on the evaluation questions.

Automatic checks (no extra LLM calls):
  answer rate         answerable questions that got a real answer (not a refusal)
  citation accuracy   answers whose CITED passage is the correct one (right file, right text)
  refusal rate        unanswerable questions that were correctly refused

Optional LLM-as-judge (--judge), slower and only as reliable as the judge model:
  faithfulness        is every claim in the answer supported by the cited passages?
  relevance           does the answer actually address the question?
"""

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.core.exceptions import AppError
from app.evaluation.metrics import EvalItem
from app.generation.chat_service import ChatService
from app.generation.llm.base import ChatMessage, LLMProvider

JUDGE_FAITHFULNESS = (
    "You are a strict fact checker. Below are source passages, a question and an answer. "
    "Is EVERY factual claim in the answer supported by the passages? Reply with YES or NO only."
)
JUDGE_RELEVANCE = (
    "You are a strict reviewer. Does the answer below directly address the question asked? "
    "Reply with YES or NO only."
)


@dataclass
class AnswerReport:
    n_answerable: int
    n_unanswerable: int
    answer_rate: float
    citation_accuracy: float
    refusal_rate: float
    mean_latency_s: float
    faithfulness: float | None = None
    relevance: float | None = None
    problems: list[dict[str, str]] = field(default_factory=list)


def source_is_correct(item: EvalItem, source: dict[str, Any]) -> bool:
    return (
        item.expected_file is not None
        and item.must_contain is not None
        and source["filename"] == item.expected_file
        and item.must_contain.lower() in source["text"].lower()
    )


def parse_verdict(text: str) -> bool | None:
    """YES -> True, NO -> False, anything else -> None (unusable, not counted)."""
    first = text.strip().split()[0].strip(".,!:;").upper() if text.strip() else ""
    return {"YES": True, "NO": False}.get(first)


async def _judge(llm: LLMProvider, instruction: str, body: str) -> bool | None:
    try:
        reply = await llm.complete(
            [ChatMessage("system", instruction), ChatMessage("user", body)],
            temperature=0.0,
            max_tokens=5,
        )
    except AppError:
        return None
    return parse_verdict(reply)


def _rate(flags: list[bool | None]) -> float | None:
    usable = [f for f in flags if f is not None]
    return sum(usable) / len(usable) if usable else None


async def evaluate_answers(
    service: ChatService,
    items: list[EvalItem],
    judge: LLMProvider | None = None,
    progress: Callable[[int, int, EvalItem, str], None] | None = None,
) -> AnswerReport:
    answered: list[bool] = []
    cited_correctly: list[bool] = []
    refused: list[bool] = []
    latencies: list[float] = []
    faithful: list[bool | None] = []
    relevant: list[bool | None] = []
    problems: list[dict[str, str]] = []

    for number, item in enumerate(items, start=1):
        started = time.perf_counter()
        try:
            session_id = await service.open_session(None)  # every question in a fresh session
            result = await service.answer(session_id, item.question)
        except AppError as exc:
            problems.append(
                {"id": item.id, "question": item.question, "issue": f"error: {exc.message}"}
            )
            if progress:
                progress(number, len(items), item, "error")
            continue
        latencies.append(time.perf_counter() - started)

        if item.answerable:
            answered.append(result.confident)
            correct = any(s["cited"] and source_is_correct(item, s) for s in result.sources)
            cited_correctly.append(correct)
            if not result.confident:
                issue = "refused an answerable question"
            elif not correct:
                issue = "answered, but did not cite the correct passage"
            else:
                issue = ""
            if issue:
                problems.append({"id": item.id, "question": item.question, "issue": issue})
            if judge is not None and result.confident:
                passages = "\n\n".join(f"[{s['ref']}] {s['text']}" for s in result.sources)
                body = (
                    f"Passages:\n{passages}\n\nQuestion: {item.question}\n\nAnswer: {result.answer}"
                )
                faithful.append(await _judge(judge, JUDGE_FAITHFULNESS, body))
                relevant.append(
                    await _judge(
                        judge,
                        JUDGE_RELEVANCE,
                        f"Question: {item.question}\n\nAnswer: {result.answer}",
                    )
                )
        else:
            refused.append(not result.confident)
            if result.confident:
                problems.append(
                    {
                        "id": item.id,
                        "question": item.question,
                        "issue": "answered an unanswerable question",
                    }
                )
        if progress:
            progress(number, len(items), item, "answered" if result.confident else "refused")

    return AnswerReport(
        n_answerable=sum(i.answerable for i in items),
        n_unanswerable=sum(not i.answerable for i in items),
        answer_rate=sum(answered) / len(answered) if answered else 0.0,
        citation_accuracy=sum(cited_correctly) / len(cited_correctly) if cited_correctly else 0.0,
        refusal_rate=sum(refused) / len(refused) if refused else 0.0,
        mean_latency_s=statistics.mean(latencies) if latencies else 0.0,
        faithfulness=_rate(faithful),
        relevance=_rate(relevant),
        problems=problems,
    )


def format_answer_report(report: AnswerReport) -> str:
    lines = [
        f"Questions: {report.n_answerable} answerable, {report.n_unanswerable} unanswerable",
        "",
        f"answered answerable questions        {report.answer_rate:6.0%}",
        f"cited the CORRECT passage            {report.citation_accuracy:6.0%}",
        f"refused unanswerable questions       {report.refusal_rate:6.0%}",
        f"mean time per question               {report.mean_latency_s:5.1f}s",
    ]
    if report.faithfulness is not None:
        lines.append(f"faithful to sources (LLM judge)      {report.faithfulness:6.0%}")
    if report.relevance is not None:
        lines.append(f"relevant to question (LLM judge)     {report.relevance:6.0%}")
    if report.problems:
        lines += ["", f"PROBLEMS ({len(report.problems)})"]
        lines += [f"  [{p['id']}] {p['question']}\n      -> {p['issue']}" for p in report.problems]
    return "\n".join(lines)
