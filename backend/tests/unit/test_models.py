from sqlalchemy.orm import Session

from app.database.models import ChatSession, Document, DocumentStatus, Message, MessageRole


def test_document_defaults(db_session: Session) -> None:
    doc = Document(
        filename="a.pdf", file_type="pdf", file_hash="h" * 64, size_bytes=10, storage_path="/x"
    )
    db_session.add(doc)
    db_session.commit()
    assert doc.status == DocumentStatus.PROCESSING
    assert doc.chunk_count == 0
    assert len(doc.id) == 32


def test_messages_are_ordered_and_isolated_per_session(db_session: Session) -> None:
    s1, s2 = ChatSession(), ChatSession()
    db_session.add_all([s1, s2])
    db_session.flush()
    db_session.add_all(
        [
            Message(session_id=s1.id, role=MessageRole.USER, content="q1"),
            Message(session_id=s1.id, role=MessageRole.ASSISTANT, content="a1", sources=[{"f": 1}]),
            Message(session_id=s2.id, role=MessageRole.USER, content="other"),
        ]
    )
    db_session.commit()
    db_session.refresh(s1)
    assert [m.content for m in s1.messages] == ["q1", "a1"]
    assert s1.messages[1].sources == [{"f": 1}]
    db_session.refresh(s2)
    assert [m.content for m in s2.messages] == ["other"]
