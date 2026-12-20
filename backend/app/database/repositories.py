"""Data-access helpers for documents.

Keeping queries here (instead of scattering `db.query(...)` through the code) means the
service layer reads like business logic and the SQL details live in one place.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Document, DocumentStatus


class DocumentRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def add(self, document: Document) -> Document:
        self._db.add(document)
        self._db.commit()
        return document

    def get(self, doc_id: str) -> Document | None:
        return self._db.get(Document, doc_id)

    def get_by_hash(self, file_hash: str) -> Document | None:
        return self._db.scalars(select(Document).where(Document.file_hash == file_hash)).first()

    def list_all(self) -> list[Document]:
        return list(self._db.scalars(select(Document).order_by(Document.created_at.desc())))

    def list_by_status(self, status: DocumentStatus) -> list[Document]:
        return list(self._db.scalars(select(Document).where(Document.status == status)))

    def delete(self, document: Document) -> None:
        self._db.delete(document)
        self._db.commit()

    def commit(self) -> None:
        self._db.commit()
