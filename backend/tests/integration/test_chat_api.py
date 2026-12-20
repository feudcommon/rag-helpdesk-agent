"""End-to-end tests of chat: real ingestion, retrieval, prompts, memory and persistence.
Only the models are faked (a scripted LLM, a word-overlap reranker)."""

import json
import re

import pytest
from fastapi.testclient import TestClient

from app.generation.prompts import NO_ANSWER_MESSAGE
from tests.fakes import OverlapReranker, ScriptedLLM

DOC = (
    (
        "Invoices are emailed on the first day of every month and payment is due in fourteen "
        "days. A late fee applies after fourteen days. "
    )
    * 3
    + "\n\n"
    + "To factory reset the router hold the reset button for ten seconds until the lights blink. "
    * 3
).encode()

QUESTION = "when are invoices emailed every month"
CHAT = "/api/v1/chat"


@pytest.fixture
def kb(client: TestClient, admin_headers: dict[str, str]) -> TestClient:
    r = client.post(
        "/api/v1/documents", headers=admin_headers, files={"file": ("faq.txt", DOC, "text/plain")}
    )
    assert r.status_code == 202
    return client


def ask(client: TestClient, message: str, session_id: str | None = None):  # type: ignore[no-untyped-def]
    body: dict[str, str] = {"message": message}
    if session_id:
        body["session_id"] = session_id
    return client.post(CHAT, json=body)


def parse_sse(text: str) -> list[tuple[str, dict]]:  # type: ignore[type-arg]
    events = []
    for block in text.strip().split("\n\n"):
        name = re.search(r"^event: (.+)$", block, re.M)
        data = re.search(r"^data: (.+)$", block, re.M)
        assert name and data, f"malformed SSE block: {block!r}"
        events.append((name.group(1), json.loads(data.group(1))))
    return events


# ---------- grounded answers ----------


def test_grounded_answer_comes_with_traceable_sources(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = "Invoices are emailed on the first day of every month [1]."
    r = ask(kb, QUESTION)
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == scripted_llm.answer and body["confident"] is True
    assert re.fullmatch(r"[0-9a-f]{32}", body["session_id"])
    source = body["sources"][0]
    assert source["ref"] == 1 and source["cited"] is True
    assert source["filename"] == "faq.txt" and "Invoices are emailed" in source["text"]
    assert source["doc_id"] and source["chunk_index"] >= 0


def test_the_prompt_contains_rules_numbered_passages_and_the_question(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    ask(kb, QUESTION)
    messages, max_tokens = scripted_llm.stream_calls[0]
    assert [m.role for m in messages] == ["system", "user"]  # first turn: no history
    assert "ONLY" in messages[0].content
    assert "[1] (faq.txt)" in messages[1].content and "Invoices are emailed" in messages[1].content
    assert messages[1].content.endswith(f"Question: {QUESTION}")
    assert max_tokens == 500
    assert scripted_llm.complete_calls == []  # no rewrite call on the first message


def test_invalid_citations_are_removed_from_the_final_answer(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = "They are emailed monthly [1] and weekly [7]."
    body = ask(kb, QUESTION).json()
    assert body["answer"] == "They are emailed monthly [1] and weekly."
    assert [s["cited"] for s in body["sources"]] == [True] + [False] * (len(body["sources"]) - 1)


def test_an_uncited_answer_still_lists_its_sources_as_not_cited(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = "They are emailed monthly."
    body = ask(kb, QUESTION).json()
    assert body["confident"] is True and body["sources"]
    assert not any(s["cited"] for s in body["sources"])


# ---------- hallucination control ----------


def test_unanswerable_question_gets_an_honest_refusal_and_never_reaches_the_llm(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    body = ask(kb, "do you sell mobile phone plans").json()
    assert body["confident"] is False and body["sources"] == []
    assert body["answer"].startswith(NO_ANSWER_MESSAGE)
    assert scripted_llm.stream_calls == [] and scripted_llm.complete_calls == []


def test_empty_knowledge_base_refuses_without_calling_the_llm(
    client: TestClient, scripted_llm: ScriptedLLM
) -> None:
    body = ask(client, QUESTION).json()
    assert body["confident"] is False and scripted_llm.stream_calls == []


def test_when_the_model_itself_says_it_cannot_answer_no_sources_are_shown(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = NO_ANSWER_MESSAGE
    body = ask(kb, QUESTION).json()
    assert body["confident"] is False and body["sources"] == []
    assert body["answer"] == NO_ANSWER_MESSAGE


# ---------- conversations ----------


def test_the_conversation_is_saved_and_can_be_read_back(kb: TestClient) -> None:
    body = ask(kb, QUESTION).json()
    sid = body["session_id"]
    items = kb.get(f"/api/v1/sessions/{sid}/messages").json()["items"]
    assert [m["role"] for m in items] == ["user", "assistant"]
    assert items[0]["content"] == QUESTION
    assert items[1]["content"] == body["answer"] and items[1]["sources"][0]["ref"] == 1
    assert items[1]["id"] == body["message_id"]


def test_follow_up_is_rewritten_and_retrieval_uses_the_rewritten_query(
    kb: TestClient, scripted_llm: ScriptedLLM, reranker: OverlapReranker
) -> None:
    sid = ask(kb, QUESTION).json()["session_id"]
    scripted_llm.rewrites = ["What late fee applies to invoices?"]
    scripted_llm.answer = "A late fee applies after fourteen days [1]."

    body = ask(kb, "what about late payments?", sid).json()

    assert body["rewritten_query"] == "What late fee applies to invoices?"
    assert reranker.calls[-1][0] == "What late fee applies to invoices?"  # search used the rewrite
    prompt = scripted_llm.stream_calls[-1][0]
    assert [m.role for m in prompt] == ["system", "user", "assistant", "user"]
    assert prompt[1].content == QUESTION  # the earlier turn is carried as history...
    assert "[1]" not in prompt[2].content  # ...without its stale citation numbers
    assert "stated on its own: What late fee applies to invoices?" in prompt[3].content
    saved = kb.get(f"/api/v1/sessions/{sid}/messages").json()["items"][-1]
    assert saved["rewritten_query"] == "What late fee applies to invoices?"


def test_standalone_questions_in_a_conversation_skip_the_rewrite_call(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    sid = ask(kb, QUESTION).json()["session_id"]
    ask(kb, "When are the invoices emailed to every customer account?", sid)
    assert scripted_llm.complete_calls == []


def test_a_failing_rewrite_does_not_break_the_conversation(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    sid = ask(kb, QUESTION).json()["session_id"]
    scripted_llm.fail_complete = True
    r = ask(kb, "what about that?", sid)
    assert r.status_code == 200 and r.json()["rewritten_query"] is None


def test_sessions_are_isolated_from_each_other(kb: TestClient, scripted_llm: ScriptedLLM) -> None:
    a = ask(kb, QUESTION).json()["session_id"]
    b = ask(kb, "how do I factory reset the router").json()["session_id"]
    assert a != b
    second_b_prompt = scripted_llm.stream_calls[-1][0]
    assert [m.role for m in second_b_prompt] == ["system", "user"]  # nothing leaked from A
    assert len(kb.get(f"/api/v1/sessions/{a}/messages").json()["items"]) == 2
    assert (
        kb.get(f"/api/v1/sessions/{b}/messages")
        .json()["items"][0]["content"]
        .startswith("how do I")
    )


def test_only_a_recent_window_of_history_is_sent_to_the_llm(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    sid = ask(kb, QUESTION).json()["session_id"]
    for _ in range(5):
        ask(kb, "When are the invoices emailed to every customer account?", sid)
    prompt = scripted_llm.stream_calls[-1][0]
    assert len(prompt) <= 1 + 6 + 1  # system + at most 6 history messages + current question


def test_long_assistant_answers_are_shortened_in_history(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = "Invoices are emailed monthly [1]. " + "More detail. " * 100
    sid = ask(kb, QUESTION).json()["session_id"]
    ask(kb, "When are the invoices emailed to every customer account?", sid)
    history_answer = scripted_llm.stream_calls[-1][0][2].content
    assert len(history_answer) <= 501 and history_answer.endswith("…")


# ---------- sessions ----------


def test_create_and_delete_a_session(client: TestClient) -> None:
    r = client.post("/api/v1/sessions")
    assert r.status_code == 201
    sid = r.json()["id"]
    assert client.get(f"/api/v1/sessions/{sid}/messages").json()["items"] == []
    assert client.delete(f"/api/v1/sessions/{sid}").status_code == 204
    assert client.get(f"/api/v1/sessions/{sid}/messages").status_code == 404


def test_deleting_a_session_removes_its_history(kb: TestClient) -> None:
    sid = ask(kb, QUESTION).json()["session_id"]
    kb.delete(f"/api/v1/sessions/{sid}")
    assert ask(kb, QUESTION, sid).status_code == 404


def test_there_is_no_endpoint_that_lists_everyones_sessions(client: TestClient) -> None:
    assert client.get("/api/v1/sessions").status_code == 405


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_unknown_session_is_a_normal_404(client: TestClient, path: str) -> None:
    r = client.post(f"/api/v1{path}", json={"message": "hi", "session_id": "0" * 32})
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_malformed_session_ids_are_rejected(client: TestClient) -> None:
    assert client.post(CHAT, json={"message": "hi", "session_id": "../../etc"}).status_code == 422
    assert client.get("/api/v1/sessions/not-a-valid-id/messages").status_code == 422


# ---------- validation ----------


@pytest.mark.parametrize("message", ["", "   \n  "])
def test_blank_messages_are_rejected(client: TestClient, message: str) -> None:
    r = ask(client, message)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_failed"


def test_overlong_messages_are_rejected(client: TestClient) -> None:
    r = ask(client, "x" * 2001)
    assert r.status_code == 422 and "too long" in r.json()["error"]["message"]


# ---------- failure handling ----------


def test_llm_outage_gives_a_clear_503_and_saves_nothing(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    sid = kb.post("/api/v1/sessions").json()["id"]
    scripted_llm.fail_stream = True
    r = ask(kb, QUESTION, sid)
    assert r.status_code == 503 and r.json()["error"]["code"] == "llm_unavailable"
    assert kb.get(f"/api/v1/sessions/{sid}/messages").json()["items"] == []


def test_an_empty_llm_answer_is_an_error_not_a_blank_message(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = ""
    assert ask(kb, QUESTION).status_code == 503


# ---------- streaming ----------


def test_stream_emits_meta_then_tokens_then_done(kb: TestClient, scripted_llm: ScriptedLLM) -> None:
    scripted_llm.answer = "Invoices are emailed monthly [1]."
    r = kb.post(f"{CHAT}/stream", json={"message": QUESTION})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    names = [n for n, _ in events]
    assert names[0] == "meta" and names[-1] == "done" and set(names[1:-1]) == {"token"}
    assert len(names) > 3  # several token events, i.e. genuinely streamed
    streamed = "".join(d["text"] for n, d in events if n == "token")
    done = events[-1][1]
    assert streamed == scripted_llm.answer == done["answer"]
    assert done["confident"] is True and done["sources"][0]["cited"] is True
    assert events[0][1]["session_id"] and done["message_id"]


def test_stream_replaces_invalid_citations_in_the_final_message(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    scripted_llm.answer = "Monthly [1] and weekly [7]."
    events = parse_sse(kb.post(f"{CHAT}/stream", json={"message": QUESTION}).text)
    assert "[7]" in "".join(d["text"] for n, d in events if n == "token")  # streamed as written...
    assert events[-1][1]["answer"] == "Monthly [1] and weekly."  # ...corrected in `done`


def test_stream_refusal_has_no_llm_call(kb: TestClient, scripted_llm: ScriptedLLM) -> None:
    events = parse_sse(
        kb.post(f"{CHAT}/stream", json={"message": "do you sell mobile phone plans"}).text
    )
    assert events[-1][0] == "done" and events[-1][1]["confident"] is False
    assert scripted_llm.stream_calls == []


def test_a_failure_mid_stream_becomes_an_error_event_and_nothing_is_saved(
    kb: TestClient, scripted_llm: ScriptedLLM
) -> None:
    sid = kb.post("/api/v1/sessions").json()["id"]
    scripted_llm.fail_midstream = True
    scripted_llm.answer = "one two three four five"
    r = kb.post(f"{CHAT}/stream", json={"message": QUESTION, "session_id": sid})
    events = parse_sse(r.text)
    assert events[-1][0] == "error" and events[-1][1]["code"] == "llm_unavailable"
    assert "done" not in [n for n, _ in events]
    assert kb.get(f"/api/v1/sessions/{sid}/messages").json()["items"] == []
