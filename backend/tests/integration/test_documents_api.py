"""API-level tests of the knowledge-base endpoints.

Starlette's TestClient runs background tasks before returning, so by the time `upload`
returns the document has already been through the real ingestion pipeline.
"""

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.database.models import Document, DocumentStatus
from app.ingestion.service import DocumentService
from app.retrieval.vector_store.chroma_store import ChromaVectorStore
from tests.fakes import HashingEmbedder, make_docx, make_pdf

ROUTER = "To reset the router, hold the reset button for ten seconds until the lights blink. "
BILLING = (
    "Invoices are emailed on the first day of every month and payment is due in fourteen days. "
)
URL = "/api/v1/documents"


def upload(
    client: TestClient, headers: dict[str, str], name: str, data: bytes, mime: str = "text/plain"
):  # type: ignore[no-untyped-def]
    return client.post(URL, headers=headers, files={"file": (name, data, mime)})


def test_upload_requires_admin_key(client: TestClient) -> None:
    r = upload(client, {}, "a.txt", b"hello world this is text")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_upload_txt_is_accepted_then_indexed(
    client: TestClient, admin_headers: dict[str, str], vector_store: ChromaVectorStore
) -> None:
    r = upload(client, admin_headers, "faq.txt", (ROUTER * 8 + "\n\n" + BILLING * 8).encode())
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "processing"  # the immediate response, before indexing finished

    doc = client.get(f"{URL}/{body['id']}").json()
    assert doc["status"] == "indexed"
    assert doc["chunk_count"] == vector_store.count() > 0
    assert doc["filename"] == "faq.txt" and doc["error_message"] is None


def test_timestamps_are_always_timezone_aware(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    created = upload(client, admin_headers, "a.txt", (ROUTER * 5).encode()).json()
    fetched = client.get(f"{URL}/{created['id']}").json()
    for body in (created, fetched):
        for key in ("created_at", "updated_at"):
            assert datetime.fromisoformat(body[key]).tzinfo is not None


def test_list_documents(client: TestClient, admin_headers: dict[str, str]) -> None:
    upload(client, admin_headers, "a.txt", (ROUTER * 5).encode())
    upload(client, admin_headers, "b.txt", (BILLING * 5).encode())
    data = client.get(URL).json()
    assert data["total"] == 2
    assert {d["filename"] for d in data["items"]} == {"a.txt", "b.txt"}


def test_duplicate_upload_is_rejected(client: TestClient, admin_headers: dict[str, str]) -> None:
    data = (ROUTER * 5).encode()
    assert upload(client, admin_headers, "a.txt", data).status_code == 202
    r = upload(client, admin_headers, "renamed.txt", data)
    assert r.status_code == 409
    assert "already uploaded as 'a.txt'" in r.json()["error"]["message"]
    assert client.get(URL).json()["total"] == 1


@pytest.mark.parametrize(
    ("name", "data", "status", "fragment"),
    [
        ("notes.exe", b"MZ....", 422, "Unsupported file type"),
        ("noext", b"hello there", 422, "Unsupported file type"),
        ("empty.txt", b"", 422, "empty"),
        ("fake.pdf", b"this is not a pdf at all", 422, "valid .pdf"),
        ("fake.docx", b"this is not a zip", 422, "valid .docx"),
        ("big.txt", b"x" * 200_001, 413, "upload limit"),
    ],
)
def test_invalid_uploads(
    client: TestClient,
    admin_headers: dict[str, str],
    name: str,
    data: bytes,
    status: int,
    fragment: str,
) -> None:
    r = upload(client, admin_headers, name, data)
    assert r.status_code == status
    assert fragment in r.json()["error"]["message"]
    assert client.get(URL).json()["total"] == 0


def test_path_traversal_in_filename_is_neutralised(
    client: TestClient, admin_headers: dict[str, str], tmp_path: Path
) -> None:
    r = upload(client, admin_headers, "../../evil.txt", (ROUTER * 5).encode())
    assert r.status_code == 202
    assert r.json()["filename"] == "evil.txt"
    assert not (tmp_path.parent / "evil.txt").exists()


def test_pdf_upload_records_page_count(
    client: TestClient, admin_headers: dict[str, str], tmp_path: Path
) -> None:
    pdf = make_pdf([ROUTER * 3, BILLING * 3], tmp_path / "m.pdf").read_bytes()
    r = upload(client, admin_headers, "m.pdf", pdf, "application/pdf")
    doc = client.get(f"{URL}/{r.json()['id']}").json()
    assert doc["status"] == "indexed" and doc["page_count"] == 2


def test_docx_upload(client: TestClient, admin_headers: dict[str, str], tmp_path: Path) -> None:
    data = make_docx(tmp_path / "g.docx", [ROUTER, BILLING]).read_bytes()
    r = upload(client, admin_headers, "g.docx", data)
    assert client.get(f"{URL}/{r.json()['id']}").json()["status"] == "indexed"


def test_scanned_pdf_ends_up_failed_with_helpful_message(
    client: TestClient,
    admin_headers: dict[str, str],
    tmp_path: Path,
    vector_store: ChromaVectorStore,
) -> None:
    pdf = make_pdf(["", ""], tmp_path / "scan.pdf").read_bytes()
    r = upload(client, admin_headers, "scan.pdf", pdf, "application/pdf")
    doc = client.get(f"{URL}/{r.json()['id']}").json()
    assert doc["status"] == "failed"
    assert "OCR" in doc["error_message"]
    assert vector_store.count() == 0


def test_chunks_endpoint_with_pagination(client: TestClient, admin_headers: dict[str, str]) -> None:
    doc_id = upload(client, admin_headers, "a.txt", (ROUTER * 30).encode()).json()["id"]
    full = client.get(f"{URL}/{doc_id}/chunks?limit=200").json()
    assert full["total"] > 3 and full["filename"] == "a.txt"
    assert [c["chunk_index"] for c in full["items"]] == list(range(full["total"]))

    page = client.get(f"{URL}/{doc_id}/chunks?offset=1&limit=2").json()
    assert [c["chunk_index"] for c in page["items"]] == [1, 2]


def test_chunks_of_unknown_document_404(client: TestClient) -> None:
    r = client.get(f"{URL}/nope/chunks")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_delete_removes_registry_vectors_and_file(
    client: TestClient,
    admin_headers: dict[str, str],
    vector_store: ChromaVectorStore,
    session_factory: sessionmaker[Session],
) -> None:
    keep = upload(client, admin_headers, "keep.txt", (BILLING * 5).encode()).json()["id"]
    gone = upload(client, admin_headers, "gone.txt", (ROUTER * 5).encode()).json()["id"]
    with session_factory() as db:
        path = Path(db.get(Document, gone).storage_path)  # type: ignore[union-attr]
    assert path.exists()

    assert client.delete(f"{URL}/{gone}", headers=admin_headers).status_code == 204

    assert client.get(f"{URL}/{gone}").status_code == 404
    assert vector_store.get_document_chunks(gone) == []
    assert not path.exists()
    assert vector_store.get_document_chunks(keep) != []  # other documents are untouched


def test_delete_requires_admin_key_and_known_id(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    assert client.delete(f"{URL}/anything").status_code == 401
    assert client.delete(f"{URL}/anything", headers=admin_headers).status_code == 404


def test_deleted_file_can_be_uploaded_again(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    data = (ROUTER * 5).encode()
    doc_id = upload(client, admin_headers, "a.txt", data).json()["id"]
    client.delete(f"{URL}/{doc_id}", headers=admin_headers)
    assert upload(client, admin_headers, "a.txt", data).status_code == 202


def test_reindex_rebuilds_chunks(
    client: TestClient, admin_headers: dict[str, str], vector_store: ChromaVectorStore
) -> None:
    doc_id = upload(client, admin_headers, "a.txt", (ROUTER * 20).encode()).json()["id"]
    before = vector_store.count()
    vector_store.delete_document(doc_id)  # simulate a damaged index
    assert vector_store.count() == 0

    r = client.post(f"{URL}/{doc_id}/reindex", headers=admin_headers)
    assert r.status_code == 202
    assert client.get(f"{URL}/{doc_id}").json()["status"] == "indexed"
    assert vector_store.count() == before


def test_reindex_recovers_a_failed_document(
    client: TestClient, admin_headers: dict[str, str], session_factory: sessionmaker[Session]
) -> None:
    doc_id = upload(client, admin_headers, "a.txt", (ROUTER * 5).encode()).json()["id"]
    with session_factory() as db:
        doc = db.get(Document, doc_id)
        doc.status, doc.error_message = DocumentStatus.FAILED, "earlier failure"  # type: ignore[union-attr]
        db.commit()
    client.post(f"{URL}/{doc_id}/reindex", headers=admin_headers)
    body = client.get(f"{URL}/{doc_id}").json()
    assert body["status"] == "indexed" and body["error_message"] is None


def test_reindex_unknown_document_404(client: TestClient, admin_headers: dict[str, str]) -> None:
    assert client.post(f"{URL}/nope/reindex", headers=admin_headers).status_code == 404


def test_cannot_delete_or_reindex_while_processing(
    client: TestClient,
    admin_headers: dict[str, str],
    session_factory: sessionmaker[Session],
) -> None:
    doc_id = upload(client, admin_headers, "a.txt", (ROUTER * 5).encode()).json()["id"]
    with session_factory() as db:
        db.get(Document, doc_id).status = DocumentStatus.PROCESSING  # type: ignore[union-attr]
        db.commit()
    assert client.delete(f"{URL}/{doc_id}", headers=admin_headers).status_code == 409
    assert client.post(f"{URL}/{doc_id}/reindex", headers=admin_headers).status_code == 409


def test_missing_original_file_blocks_reindex(
    client: TestClient, admin_headers: dict[str, str], session_factory: sessionmaker[Session]
) -> None:
    doc_id = upload(client, admin_headers, "a.txt", (ROUTER * 5).encode()).json()["id"]
    with session_factory() as db:
        Path(db.get(Document, doc_id).storage_path).unlink()  # type: ignore[union-attr]
    r = client.post(f"{URL}/{doc_id}/reindex", headers=admin_headers)
    assert r.status_code == 409 and "missing" in r.json()["error"]["message"]


def test_unexpected_pipeline_crash_is_recorded_not_raised(
    client: TestClient,
    admin_headers: dict[str, str],
    document_service: DocumentService,
    embedder: HashingEmbedder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def explode(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("model exploded")

    monkeypatch.setattr(embedder, "embed_documents", explode)
    doc_id = upload(client, admin_headers, "a.txt", (ROUTER * 5).encode()).json()["id"]
    doc = client.get(f"{URL}/{doc_id}").json()
    assert doc["status"] == "failed"
    assert doc["error_message"] == "Unexpected error while indexing. See server logs."


def test_recover_interrupted_marks_stuck_documents_failed(
    client: TestClient,
    admin_headers: dict[str, str],
    document_service: DocumentService,
    session_factory: sessionmaker[Session],
) -> None:
    doc_id = upload(client, admin_headers, "a.txt", (ROUTER * 5).encode()).json()["id"]
    with session_factory() as db:
        db.get(Document, doc_id).status = DocumentStatus.PROCESSING  # type: ignore[union-attr]
        db.commit()
    assert document_service.recover_interrupted() == 1
    body = client.get(f"{URL}/{doc_id}").json()
    assert body["status"] == "failed" and "interrupted" in body["error_message"]
