from app.memory.history_manager import HistoryManager


def turns(n: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for i in range(n):
        out += [("user", f"question {i}"), ("assistant", f"answer {i}")]
    return out


def manager(**kw: int) -> HistoryManager:
    params = {"max_messages": 6, "max_chars": 2000, "assistant_max_chars": 500}
    params.update(kw)
    return HistoryManager(**params)


def test_only_the_most_recent_messages_are_kept() -> None:
    result = manager(max_messages=4).build(turns(5))
    assert [m.content for m in result] == ["question 3", "answer 3", "question 4", "answer 4"]


def test_history_always_starts_with_a_user_message() -> None:
    result = manager(max_messages=3).build(turns(3))  # window would start on an answer
    assert result[0].role == "user" and [m.content for m in result][0] == "question 2"


def test_old_answers_are_shortened() -> None:
    result = manager(assistant_max_chars=20).build([("user", "q"), ("assistant", "x" * 100)])
    assert result[1].content == "x" * 20 + "…"


def test_citation_numbers_are_removed_from_old_answers() -> None:
    result = manager().build(
        [("user", "q"), ("assistant", "Hold the button [1] for ten seconds [2].")]
    )
    assert result[1].content == "Hold the button for ten seconds."


def test_oldest_messages_are_dropped_to_meet_the_character_budget() -> None:
    big = [
        ("user", "a" * 600),
        ("assistant", "b" * 400),
        ("user", "c" * 600),
        ("assistant", "d" * 400),
    ]
    result = manager(max_chars=1100, assistant_max_chars=500).build(big)
    assert [m.content[0] for m in result] == ["c", "d"]


def test_zero_window_means_no_history() -> None:
    assert manager(max_messages=0).build(turns(3)) == []


def test_empty_conversation() -> None:
    assert manager().build([]) == []


def test_everything_too_big_yields_empty_history_not_an_error() -> None:
    assert manager(max_chars=5).build([("user", "x" * 50), ("assistant", "y" * 50)]) == []
