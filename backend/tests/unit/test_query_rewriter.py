import pytest

from app.generation.llm.base import ChatMessage
from app.generation.query_rewriter import QueryRewriter, needs_rewrite
from tests.fakes import ScriptedLLM

HISTORY = [
    ChatMessage("user", "How do I reset the router?"),
    ChatMessage("assistant", "Hold the reset button."),
]


@pytest.mark.parametrize(
    "question",
    [
        "What if that doesn't work?",
        "and the price?",
        "How much is it per month for the plan?",
        "what about Gigabit",
        "Why?",
        "Can I do the same on the other one?",
    ],
)
def test_dependent_questions_need_rewriting(question: str) -> None:
    assert needs_rewrite(question)


@pytest.mark.parametrize(
    "question",
    [
        "How long is the password reset link valid for customers?",
        "What is the early termination fee for a twelve month contract?",
    ],
)
def test_standalone_questions_do_not(question: str) -> None:
    assert not needs_rewrite(question)


async def test_first_message_never_calls_the_llm() -> None:
    llm = ScriptedLLM()
    result = await QueryRewriter(llm).rewrite("What if that fails?", [])
    assert result.query == "What if that fails?" and not result.changed and llm.complete_calls == []


async def test_standalone_question_skips_the_llm() -> None:
    llm = ScriptedLLM()
    q = "How long is the password reset link valid for customers?"
    result = await QueryRewriter(llm).rewrite(q, HISTORY)
    assert result.query == q and llm.complete_calls == []


async def test_follow_up_is_rewritten_deterministically() -> None:
    llm = ScriptedLLM()
    llm.rewrites = ["What should I do if resetting the router does not work?"]
    result = await QueryRewriter(llm, max_tokens=60).rewrite("What if that doesn't work?", HISTORY)
    assert result.changed
    assert result.query == "What should I do if resetting the router does not work?"
    messages, temperature, max_tokens = llm.complete_calls[0]
    assert temperature == 0.0 and max_tokens == 60
    assert "Hold the reset button." in messages[1].content  # the history was supplied


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('"What is the price of the Plus plan?"', "What is the price of the Plus plan?"),
        ("Standalone question: What is the price?", "What is the price?"),
        ("What is the price?\nThis rewrites your question.", "What is the price?"),
        ("  \n What is the price?  ", "What is the price?"),
    ],
)
async def test_llm_output_is_cleaned(raw: str, expected: str) -> None:
    llm = ScriptedLLM()
    llm.rewrites = [raw]
    assert (await QueryRewriter(llm).rewrite("and the price?", HISTORY)).query == expected


@pytest.mark.parametrize("raw", ["", "   \n  ", "x" * 400])
async def test_unusable_output_falls_back_to_the_original(raw: str) -> None:
    llm = ScriptedLLM()
    llm.rewrites = [raw]
    result = await QueryRewriter(llm).rewrite("and the price?", HISTORY)
    assert result.query == "and the price?" and not result.changed


async def test_llm_failure_never_breaks_chat() -> None:
    llm = ScriptedLLM()
    llm.fail_complete = True
    result = await QueryRewriter(llm).rewrite("and the price?", HISTORY)
    assert result.query == "and the price?" and not result.changed


async def test_unchanged_rewrite_is_reported_as_unchanged() -> None:
    llm = ScriptedLLM()
    llm.rewrites = ["and the price?"]
    assert not (await QueryRewriter(llm).rewrite("and the price?", HISTORY)).changed
