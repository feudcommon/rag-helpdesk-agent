import pytest

from app.core.exceptions import NotFoundError
from app.memory.session_store import SessionStore


def test_create_and_get(session_store: SessionStore) -> None:
    created = session_store.create()
    assert len(created.id) == 32 and session_store.get(created.id).id == created.id


def test_unknown_session_raises(session_store: SessionStore) -> None:
    for call in (session_store.get, session_store.messages, session_store.delete):
        with pytest.raises(NotFoundError):
            call("0" * 32)


def test_exchange_is_stored_in_order_with_sources(session_store: SessionStore) -> None:
    sid = session_store.create().id
    msg_id = session_store.add_exchange(sid, "q", "a [1]", [{"ref": 1}], "standalone q")
    messages = session_store.messages(sid)
    assert [m.role.value for m in messages] == ["user", "assistant"]
    assert messages[1].id == msg_id and messages[1].sources == [{"ref": 1}]
    assert messages[1].rewritten_query == "standalone q" and messages[0].sources is None


def test_title_comes_from_the_first_question_only(session_store: SessionStore) -> None:
    sid = session_store.create().id
    session_store.add_exchange(sid, "  How do I\nreset it?  ", "a", [], None)
    session_store.add_exchange(sid, "second question", "a", [], None)
    assert session_store.get(sid).title == "How do I reset it?"


def test_long_titles_are_truncated(session_store: SessionStore) -> None:
    sid = session_store.create().id
    session_store.add_exchange(sid, "x" * 500, "a", [], None)
    assert len(session_store.get(sid).title or "") == 60


def test_history_returns_the_latest_messages_oldest_first(session_store: SessionStore) -> None:
    sid = session_store.create().id
    for i in range(4):
        session_store.add_exchange(sid, f"q{i}", f"a{i}", [], None)
    assert session_store.history(sid, 3) == [
        ("assistant", "a2"),
        ("user", "q3"),
        ("assistant", "a3"),
    ]
    assert session_store.history(sid, 0) == []


def test_sessions_never_see_each_others_messages(session_store: SessionStore) -> None:
    a, b = session_store.create().id, session_store.create().id
    session_store.add_exchange(a, "secret question", "secret answer", [], None)
    assert session_store.history(b, 10) == [] and session_store.messages(b) == []


def test_adding_to_a_missing_session_fails_cleanly(session_store: SessionStore) -> None:
    with pytest.raises(NotFoundError):
        session_store.add_exchange("0" * 32, "q", "a", [], None)


def test_deleting_a_session_removes_its_messages(session_store: SessionStore) -> None:
    keep, drop = session_store.create().id, session_store.create().id
    session_store.add_exchange(keep, "q", "a", [], None)
    session_store.add_exchange(drop, "q", "a", [], None)
    session_store.delete(drop)
    assert session_store.history(drop, 10) == []
    assert len(session_store.messages(keep)) == 2
