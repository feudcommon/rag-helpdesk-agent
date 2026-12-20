"""Document service: the application logic for managing the knowledge base.

Coordinates three things that must stay consistent:
  1. the file on disk            (uploads/<doc_id>.<ext>)
  2. the registry row in the SQL database (status, chunk count, errors)
  3. the chunks + vectors in the vector store

Every method opens its own short-lived DB session. That matters for ingestion, which runs
in a background thread after the HTTP request (and its session) has already finished.
"""

import hashlib
import threading
import uuid
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from app.core.exceptions import (
    AppError,
    ConflictError,
    DuplicateDocumentError,
    NotFoundError,
    PayloadTooLargeError,
    ValidationFailedError,
)
from app.core.logging import get_logger
from app.database.models import Document, DocumentStatus
from app.database.repositories import DocumentRepository
from app.ingestion.loaders import SUPPORTED_TYPES
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.types import Chunk
from app.retrieval.vector_store.base import VectorStore

logger = get_logger(__name__)

# One document is embedded at a time: bounds memory use and avoids CPU thrashing.
_INGEST_LOCK = threading.Lock()

_MAGIC = {"pdf": b"%PDF", "docx": b"PK"}  # DOCX is a ZIP archive


class DocumentService:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        pipeline: IngestionPipeline,
        vector_store: VectorStore,
        upload_dir: Path,
        max_upload_bytes: int,
    ) -> None:
        self._session_factory = session_factory
        self._pipeline = pipeline
        self._store = vector_store
        self._upload_dir = upload_dir
        self._max_upload_bytes = max_upload_bytes

    @property
    def max_upload_bytes(self) -> int:
        return self._max_upload_bytes

    # ---------- upload ----------

    def register_upload(self, filename: str, data: bytes) -> Document:
        """Validate and store an upload and create its registry row (status: processing).

        The expensive work happens later in `ingest`, so the HTTP request can return fast.
        """
        safe_name = Path(filename or "").name
        file_type = Path(safe_name).suffix.lower().lstrip(".")
        if file_type not in SUPPORTED_TYPES:
            raise ValidationFailedError(
                f"Unsupported file type '.{file_type}'. Allowed: "
                + ", ".join(f".{t}" for t in SUPPORTED_TYPES)
            )
        if not data:
            raise ValidationFailedError("The uploaded file is empty.")
        if len(data) > self._max_upload_bytes:
            raise PayloadTooLargeError(
                f"File exceeds the {self._max_upload_bytes // (1024 * 1024)} MB upload limit."
            )
        magic = _MAGIC.get(file_type)
        if magic and not data.startswith(magic):
            raise ValidationFailedError(f"The file does not look like a valid .{file_type} file.")

        file_hash = hashlib.sha256(data).hexdigest()
        doc_id = uuid.uuid4().hex
        self._upload_dir.mkdir(parents=True, exist_ok=True)
        storage_path = self._upload_dir / f"{doc_id}.{file_type}"

        with self._session_factory() as db:
            repo = DocumentRepository(db)
            existing = repo.get_by_hash(file_hash)
            if existing is not None:
                raise DuplicateDocumentError(
                    f"This file was already uploaded as '{existing.filename}'. "
                    "Delete or re-index that document instead."
                )
            storage_path.write_bytes(data)
            try:
                document = repo.add(
                    Document(
                        id=doc_id,
                        filename=safe_name,
                        file_type=file_type,
                        file_hash=file_hash,
                        size_bytes=len(data),
                        storage_path=str(storage_path),
                        status=DocumentStatus.PROCESSING,
                    )
                )
            except Exception:
                storage_path.unlink(missing_ok=True)
                raise
        logger.info("document_registered", extra={"doc_id": doc_id, "file": safe_name})
        return document

    # ---------- background ingestion ----------

    def ingest(self, doc_id: str) -> None:
        """Run the pipeline for a registered document. Never raises: failures are recorded."""
        with _INGEST_LOCK, self._session_factory() as db:
            repo = DocumentRepository(db)
            document = repo.get(doc_id)
            if document is None:
                logger.warning("ingest_skipped_missing_document", extra={"doc_id": doc_id})
                return
            try:
                result = self._pipeline.process(
                    Path(document.storage_path), document.file_type, document.id, document.filename
                )
                document.status = DocumentStatus.INDEXED
                document.chunk_count = result.chunk_count
                document.page_count = result.page_count
                document.error_message = None
            except AppError as exc:  # expected failures carry a user-friendly message
                self._mark_failed(document, exc.message)
            except Exception:
                logger.exception("ingestion_crashed", extra={"doc_id": doc_id})
                self._mark_failed(document, "Unexpected error while indexing. See server logs.")
            repo.commit()

    def _mark_failed(self, document: Document, message: str) -> None:
        logger.warning("ingestion_failed", extra={"doc_id": document.id, "file": document.filename})
        document.status = DocumentStatus.FAILED
        document.chunk_count = 0
        document.error_message = message

    def start_reindex(self, doc_id: str) -> Document:
        """Flip a document back to 'processing'; the caller then schedules `ingest`."""
        with self._session_factory() as db:
            repo = DocumentRepository(db)
            document = self._require(repo, doc_id)
            self._refuse_if_processing(document)
            if not Path(document.storage_path).exists():
                raise ConflictError("The original file is missing from disk; upload it again.")
            document.status = DocumentStatus.PROCESSING
            document.error_message = None
            repo.commit()
            return document

    def recover_interrupted(self) -> int:
        """Mark documents stuck in 'processing' (server stopped mid-ingestion) as failed."""
        with self._session_factory() as db:
            repo = DocumentRepository(db)
            stuck = repo.list_by_status(DocumentStatus.PROCESSING)
            for document in stuck:
                document.status = DocumentStatus.FAILED
                document.error_message = (
                    "Indexing was interrupted by a server restart. Re-index it."
                )
            repo.commit()
            return len(stuck)

    # ---------- read / delete ----------

    def list_documents(self) -> list[Document]:
        with self._session_factory() as db:
            return DocumentRepository(db).list_all()

    def get(self, doc_id: str) -> Document:
        with self._session_factory() as db:
            return self._require(DocumentRepository(db), doc_id)

    def get_chunks(self, doc_id: str) -> list[Chunk]:
        self.get(doc_id)  # raises NotFoundError for unknown documents
        return self._store.get_document_chunks(doc_id)

    def delete(self, doc_id: str) -> None:
        with self._session_factory() as db:
            repo = DocumentRepository(db)
            document = self._require(repo, doc_id)
            self._refuse_if_processing(document)
            storage_path = Path(document.storage_path)
            self._store.delete_document(doc_id)  # vectors first, then registry, then file
            repo.delete(document)
            storage_path.unlink(missing_ok=True)
        logger.info("document_deleted", extra={"doc_id": doc_id})

    # ---------- helpers ----------

    @staticmethod
    def _require(repo: DocumentRepository, doc_id: str) -> Document:
        document = repo.get(doc_id)
        if document is None:
            raise NotFoundError("Document not found.")
        return document

    @staticmethod
    def _refuse_if_processing(document: Document) -> None:
        if document.status == DocumentStatus.PROCESSING:
            raise ConflictError("This document is still being processed. Try again shortly.")
