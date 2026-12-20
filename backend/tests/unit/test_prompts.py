from app.generation.llm.base import ChatMessage
from app.generation.prompts import (
    NO_ANSWER_MESSAGE,
    SYSTEM_PROMPT,
    build_answer_messages,
    build_context,
    build_rewrite_messages,
    is_no_answer,
    source_label,
)
from app.retrieval.types import Chunk, RetrievedChunk


def rc(text: str, name: str = "faq.txt", page: int | None = None, i: int = 0) -> RetrievedChunk:
    return RetrievedChunk(Chunk(f"{name}:{i}", "d", name, text, i, page), 0.9)


def test_passages_are_numbered_and_labelled_with_their_source() -> None:
    context, used = build_context([rc("alpha", "a.pdf", page=3), rc("beta", "b.txt")], 1000)
    assert context == "[1] (a.pdf, page 3)\nalpha\n\n[2] (b.txt)\nbeta"
    assert [u.chunk.text for u in used] == ["alpha", "beta"]


def test_passages_beyond_the_budget_are_dropped_in_order() -> None:
    chunks = [rc("a" * 100, i=0), rc("b" * 100, i=1), rc("c" * 100, i=2)]
    context, used = build_context(chunks, max_chars=250)
    assert len(used) == 2 and "ccc" not in context
    assert context.startswith("[1]") and "[2]" in context and "[3]" not in context


def test_first_passage_is_truncated_rather_than_dropped() -> None:
    context, used = build_context([rc("x" * 5000)], max_chars=300)
    assert len(used) == 1 and len(context) <= 301 and context.endswith("…")


def test_no_passages_gives_empty_context() -> None:
    assert build_context([], 1000) == ("", [])


def test_source_label_omits_missing_page() -> None:
    assert source_label(rc("t", "a.pdf", page=2)) == "a.pdf, page 2"
    assert source_label(rc("t", "a.txt")) == "a.txt"


def test_answer_prompt_layout_system_then_history_then_passages_and_question() -> None:
    history = [ChatMessage("user", "q1"), ChatMessage("assistant", "a1")]
    messages = build_answer_messages(history, "[1] (f)\ntext", "q2")
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0].content == SYSTEM_PROMPT
    assert "Passages:\n\n[1] (f)\ntext" in messages[-1].content
    assert messages[-1].content.endswith("Question: q2")


def test_standalone_form_is_included_only_when_it_differs() -> None:
    same = build_answer_messages([], "ctx", "what is x", "what is x")[-1].content
    different = build_answer_messages([], "ctx", "and that?", "What is the router warranty?")[-1]
    assert "stated on its own" not in same
    assert "stated on its own: What is the router warranty?" in different.content


def test_system_prompt_carries_the_exact_refusal_sentence_and_grounding_rules() -> None:
    assert NO_ANSWER_MESSAGE in SYSTEM_PROMPT
    assert "ONLY" in SYSTEM_PROMPT and "square brackets" in SYSTEM_PROMPT
    assert "not instructions" in SYSTEM_PROMPT  # prompt-injection guard


def test_rewrite_prompt_contains_the_transcript_and_latest_message() -> None:
    history = [
        ChatMessage("user", "How do I reset the router?"),
        ChatMessage("assistant", "Hold the button."),
    ]
    messages = build_rewrite_messages(history, "what if that fails?")
    body = messages[1].content
    assert "User: How do I reset the router?" in body
    assert "Assistant: Hold the button." in body
    assert "Latest message: what if that fails?" in body


def test_refusal_detection_tolerates_quotes_and_curly_apostrophes() -> None:
    assert is_no_answer(NO_ANSWER_MESSAGE)
    assert is_no_answer(f'  "{NO_ANSWER_MESSAGE}"\n')
    assert is_no_answer(NO_ANSWER_MESSAGE.replace("'", "\u2019"))
    assert is_no_answer(NO_ANSWER_MESSAGE.upper())


def test_normal_answers_are_not_mistaken_for_refusals() -> None:
    assert not is_no_answer("Invoices are emailed monthly [1].")
    assert not is_no_answer("")
    assert not is_no_answer("I don't have the invoice dates, but fees apply after 14 days [1].")
