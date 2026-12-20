import pytest
from fastapi.testclient import TestClient

from app.evaluation.answer_eval import (
    evaluate_answers,
    format_answer_report,
    parse_verdict,
    source_is_correct,
)
from app.evaluation.metrics import EvalItem
from app.generation.chat_service import ChatService
from tests.fakes import ScriptedLLM
from tests.integration.test_chat_api import DOC

ANSWERABLE = EvalItem(
    "a1",
    "when are invoices emailed every month",
    True,
    expected_file="faq.txt",
    must_contain="Invoices are emailed",
)
UNANSWERABLE = EvalItem("u1", "do you sell mobile phone plans", False)


@pytest.fixture
def kb(client: TestClient, admin_headers: dict[str, str]) -> None:
    client.post(
        "/api/v1/documents", headers=admin_headers, files={"file": ("faq.txt", DOC, "text/plain")}
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [("YES", True), ("yes.", True), (" No, it is not", False), ("Maybe", None), ("", None)],
)
def test_judge_verdict_parsing(text: str, expected: bool | None) -> None:
    assert parse_verdict(text) is expected


def test_source_correctness_needs_file_and_text() -> None:
    src = {"filename": "faq.txt", "text": "Invoices are emailed monthly"}
    assert source_is_correct(ANSWERABLE, src)
    assert not source_is_correct(ANSWERABLE, {**src, "filename": "other.txt"})
    assert not source_is_correct(ANSWERABLE, {**src, "text": "nothing relevant"})


async def test_a_well_behaved_system_scores_perfectly(
    kb: None, chat_service: ChatService, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = "Invoices are emailed on the first day of every month [1]."
    report = await evaluate_answers(chat_service, [ANSWERABLE, UNANSWERABLE])
    assert (report.answer_rate, report.citation_accuracy, report.refusal_rate) == (1.0, 1.0, 1.0)
    assert report.problems == [] and report.faithfulness is None


async def test_answers_without_citations_are_flagged(
    kb: None, chat_service: ChatService, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = "Invoices are emailed monthly."
    report = await evaluate_answers(chat_service, [ANSWERABLE])
    assert report.answer_rate == 1.0 and report.citation_accuracy == 0.0
    assert "did not cite" in report.problems[0]["issue"]


async def test_answering_an_unanswerable_question_is_flagged(
    kb: None, chat_service: ChatService, scripted_llm: ScriptedLLM
) -> None:
    trick = EvalItem("u2", "when are invoices emailed every month", False)
    report = await evaluate_answers(chat_service, [trick])
    assert report.refusal_rate == 0.0 and "answered an unanswerable" in report.problems[0]["issue"]


async def test_llm_outage_is_recorded_as_a_problem_not_a_crash(
    kb: None, chat_service: ChatService, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.fail_stream = True
    report = await evaluate_answers(chat_service, [ANSWERABLE])
    assert "error" in report.problems[0]["issue"]


async def test_judge_scores_are_aggregated(
    kb: None, chat_service: ChatService, scripted_llm: ScriptedLLM
) -> None:
    judge = ScriptedLLM()
    judge.rewrites = ["YES", "NO"]  # faithfulness verdict, relevance verdict
    report = await evaluate_answers(chat_service, [ANSWERABLE], judge=judge)
    assert report.faithfulness == 1.0 and report.relevance == 0.0
    assert "LLM judge" in format_answer_report(report)


async def test_progress_callback_is_called_for_every_question(
    kb: None, chat_service: ChatService
) -> None:
    seen: list[tuple[int, str]] = []
    await evaluate_answers(
        chat_service, [ANSWERABLE, UNANSWERABLE], progress=lambda n, t, i, o: seen.append((n, o))
    )
    assert seen == [(1, "answered"), (2, "refused")]
