"""Document API routes for querying document metadata, manifests, and elements."""
from pathlib import Path
import shutil
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.dependencies import (
    get_artifact_repo,
    get_auth,
    get_db,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.document_schema import (
    DocumentResponse,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.access_control import (
    AuthContext,
    UserRole,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
    ArtifactRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.document_repository import (
    DocumentRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.element_repository import (
    ElementRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.page_repository import (
    PageRepository,
)
from multi_agent_rag.shared.schemas.manifest import DocumentManifest

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get("", response_model=list[DocumentResponse], summary="List ingested documents")
async def list_documents(
    status: str | None = Query(None, description="Filter by status (e.g. completed, failed)"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
) -> list[DocumentResponse]:
    """Lists documents belonging to the authenticated tenant."""
    docs = await DocumentRepository.list_documents(
        db,
        tenant_id=auth.tenant_id,
        status=status,
        limit=limit,
        offset=offset,
    )
    return [
        DocumentResponse(
            document_id=d.id,
            version=d.version,
            tenant_id=d.tenant_id,
            file_name=d.file_name,
            file_hash=d.file_hash,
            mime_type=d.mime_type,
            file_size_bytes=d.file_size_bytes,
            status=d.status,
            pipeline_type=d.pipeline_type,
            total_pages=d.total_pages,
            raw_storage_path=d.raw_storage_path,
            manifest_storage_path=d.manifest_storage_path,
            error_message=d.error_message,
            custom_metadata=d.custom_metadata,
            created_at=d.created_at,
            updated_at=d.updated_at,
        )
        for d in docs
    ]


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get document details")
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
) -> DocumentResponse:
    """Retrieves metadata and status for a specific document."""
    doc = await DocumentRepository.get_by_id(db, document_id=document_id, tenant_id=auth.tenant_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    return DocumentResponse(
        document_id=doc.id,
        version=doc.version,
        tenant_id=doc.tenant_id,
        file_name=doc.file_name,
        file_hash=doc.file_hash,
        mime_type=doc.mime_type,
        file_size_bytes=doc.file_size_bytes,
        status=doc.status,
        pipeline_type=doc.pipeline_type,
        total_pages=doc.total_pages,
        raw_storage_path=doc.raw_storage_path,
        manifest_storage_path=doc.manifest_storage_path,
        error_message=doc.error_message,
        custom_metadata=doc.custom_metadata,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.get("/{document_id}/manifest", response_model=DocumentManifest, summary="Retrieve canonical Document Manifest")
async def get_document_manifest(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
    artifact_repo: ArtifactRepository = Depends(get_artifact_repo),
) -> DocumentManifest:
    """Delivers canonical DocumentManifest consumed by Agent 2 (Chunking & Enrichment)."""
    doc = await DocumentRepository.get_by_id(db, document_id=document_id, tenant_id=auth.tenant_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    manifest = artifact_repo.get_manifest(tenant_id=auth.tenant_id, document_id=document_id)
    if not manifest:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Manifest has not yet been generated or document is still processing",
        )
    return manifest


@router.get("/{document_id}/elements", summary="Get extracted elements list")
async def get_document_elements(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
):
    """Returns all extracted content elements for the document."""
    doc = await DocumentRepository.get_by_id(db, document_id=document_id, tenant_id=auth.tenant_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    elements = await ElementRepository.get_by_document(db, document_id=document_id)
    return [
        {
            "element_id": e.element_id,
            "page_number": e.page_number,
            "element_type": e.element_type,
            "reading_order_index": e.reading_order_index,
            "text": e.text,
            "confidence": e.confidence,
            "parent_element_id": e.parent_element_id,
            "level": e.level,
            "properties": e.properties,
        }
        for e in elements
    ]


@router.get("/{document_id}/pages", summary="Get extracted pages summary")
async def get_document_pages(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
):
    """Returns page classification and dimension metadata."""
    doc = await DocumentRepository.get_by_id(db, document_id=document_id, tenant_id=auth.tenant_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    pages = await PageRepository.get_by_document(db, document_id=document_id)
    return [
        {
            "page_number": p.page_number,
            "classification": p.classification,
            "width": p.width,
            "height": p.height,
            "has_tables": p.has_tables,
            "has_images": p.has_images,
            "has_ocr": p.has_ocr,
            "ocr_confidence": p.ocr_confidence,
        }
        for p in pages
    ]


@router.get("/{document_id}/file", summary="Open or download the original uploaded company document")
async def get_document_file(
    document_id: str,
    download: bool = Query(default=False, description="Set true to force attachment download"),
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
):
    """Streams the original uploaded file strictly for its owning company tenant (or Super Admin inspect tenant)."""
    doc = await DocumentRepository.get_by_id(db, document_id=document_id, tenant_id=auth.tenant_id)
    if not doc or not doc.raw_storage_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document file not found")

    file_path = Path(doc.raw_storage_path).resolve()
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document file missing on disk")

    disposition = "attachment" if download else "inline"
    safe_name = (doc.file_name or file_path.name).replace('"', "")
    return FileResponse(
        path=str(file_path),
        media_type=doc.mime_type or "application/octet-stream",
        headers={"Content-Disposition": f'{disposition}; filename="{safe_name}"'},
    )


@router.delete("/{document_id}", summary="Delete a company document and all derived chunks, vectors & artifacts")
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
):
    """Allows Company Admins (own tenant) and Super Admins to permanently delete a document and its indexed data."""
    if auth.role not in (UserRole.ADMIN, UserRole.SUPER_ADMIN, UserRole.EDITOR):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only Company Admins and Super Admins can delete documents.",
        )

    doc = await DocumentRepository.get_by_id(db, document_id=document_id, tenant_id=auth.tenant_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    doc_tenant = doc.tenant_id
    doc_name = doc.file_name
    raw_path = doc.raw_storage_path

    from database.models import (
        ChunkModel,
        DocumentModel,
        ElementModel,
        IndexJobModel,
        JobModel,
        PageModel,
        VectorPointModel,
    )

    # Delete all dependent records cleanly inside the transaction (works even when SQLite FK cascade is disabled)
    await db.execute(
        delete(VectorPointModel).where(
            VectorPointModel.document_id == document_id,
            VectorPointModel.tenant_id == doc_tenant,
        )
    )
    await db.execute(delete(IndexJobModel).where(IndexJobModel.document_id == document_id))
    await db.execute(delete(ChunkModel).where(ChunkModel.document_id == document_id))
    await db.execute(delete(JobModel).where(JobModel.document_id == document_id))
    await db.execute(delete(ElementModel).where(ElementModel.document_id == document_id))
    await db.execute(delete(PageModel).where(PageModel.document_id == document_id))

    # Check if any other document references the same raw_storage_path before unlinking
    shared_raw = (
        await db.execute(
            select(DocumentModel.id).where(
                DocumentModel.raw_storage_path == raw_path,
                DocumentModel.id != document_id,
            )
        )
    ).first()

    await db.execute(
        delete(DocumentModel).where(
            DocumentModel.id == document_id,
            DocumentModel.tenant_id == doc_tenant,
        )
    )
    await db.commit()

    # Delete vectors from ChromaDB collection & lexical records from Agent 09 sparse index
    try:
        from agents.agent_04_indexing_embedding.app.config import settings as a4_settings
        from agents.agent_04_indexing_embedding.app.core.vector_router import VectorStoreRouter
        VectorStoreRouter().delete_document_points(
            collection_name=a4_settings.collection_name,
            tenant_id=doc_tenant,
            document_id=document_id,
        )
    except Exception:
        pass

    try:
        from agents.agent_09_sparse_retrieval.interface import Agent09Interface
        Agent09Interface.delete_document(tenant_id=doc_tenant, document_id=document_id)
    except Exception:
        pass

    # Best-effort disk artifact cleanup
    if raw_path and not shared_raw:
        try:
            rp = Path(raw_path).resolve()
            if rp.exists() and rp.is_file():
                rp.unlink()
        except Exception:
            pass

    storage_root = settings.storage_path
    shutil.rmtree(storage_root / "tenants" / doc_tenant / "documents" / document_id, ignore_errors=True)
    for folder in ("enriched", "chunks", "indexes"):
        folder_dir = storage_root / folder / doc_tenant
        if folder_dir.exists():
            for artifact in folder_dir.glob(f"{document_id}*"):
                try:
                    if artifact.is_file():
                        artifact.unlink()
                    elif artifact.is_dir():
                        shutil.rmtree(artifact, ignore_errors=True)
                except Exception:
                    pass

    return {
        "status": "deleted",
        "document_id": document_id,
        "file_name": doc_name,
        "tenant_id": doc_tenant,
    }

