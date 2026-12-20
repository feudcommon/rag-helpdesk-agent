"""Knowledge-base management endpoints.

Reading is open (the chat UI shows sources); anything that changes the knowledge base
(upload, delete, re-index) requires the admin API key.
"""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Response, UploadFile

from app.api.deps import get_document_service
from app.core.security import require_admin
from app.ingestion.service import DocumentService
from app.schemas.documents import ChunkOut, ChunkPage, DocumentList, DocumentOut

router = APIRouter(prefix="/documents", tags=["documents"])

ServiceDep = Annotated[DocumentService, Depends(get_document_service)]


@router.post(
    "",
    response_model=DocumentOut,
    status_code=202,
    dependencies=[Depends(require_admin)],
    summary="Upload a document (PDF, TXT or DOCX) and index it in the background",
)
def upload_document(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File(description="PDF, TXT or DOCX")],
    service: ServiceDep,
) -> DocumentOut:
    # Read one byte past the limit so oversized files are detected without loading them fully.
    data = file.file.read(service.max_upload_bytes + 1)
    document = service.register_upload(file.filename or "", data)
    background_tasks.add_task(service.ingest, document.id)
    return DocumentOut.model_validate(document)


@router.get("", response_model=DocumentList, summary="List all documents")
def list_documents(service: ServiceDep) -> DocumentList:
    items = [DocumentOut.model_validate(d) for d in service.list_documents()]
    return DocumentList(items=items, total=len(items))


@router.get("/{doc_id}", response_model=DocumentOut, summary="Get one document (poll its status)")
def get_document(doc_id: str, service: ServiceDep) -> DocumentOut:
    return DocumentOut.model_validate(service.get(doc_id))


@router.get(
    "/{doc_id}/chunks",
    response_model=ChunkPage,
    summary="Inspect the chunks a document was split into",
)
def get_document_chunks(
    doc_id: str,
    service: ServiceDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ChunkPage:
    document = service.get(doc_id)
    chunks = service.get_chunks(doc_id)
    page = chunks[offset : offset + limit]
    return ChunkPage(
        doc_id=doc_id,
        filename=document.filename,
        total=len(chunks),
        offset=offset,
        limit=limit,
        items=[ChunkOut(chunk_index=c.chunk_index, page=c.page, text=c.text) for c in page],
    )


@router.post(
    "/{doc_id}/reindex",
    response_model=DocumentOut,
    status_code=202,
    dependencies=[Depends(require_admin)],
    summary="Re-run ingestion on the stored file",
)
def reindex_document(
    doc_id: str, background_tasks: BackgroundTasks, service: ServiceDep
) -> DocumentOut:
    document = service.start_reindex(doc_id)
    background_tasks.add_task(service.ingest, document.id)
    return DocumentOut.model_validate(document)


@router.delete(
    "/{doc_id}",
    status_code=204,
    dependencies=[Depends(require_admin)],
    summary="Delete a document, its chunks and its stored file",
)
def delete_document(doc_id: str, service: ServiceDep) -> Response:
    service.delete(doc_id)
    return Response(status_code=204)
