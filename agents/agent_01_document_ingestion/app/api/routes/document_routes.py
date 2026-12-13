"""Document API routes for querying document metadata, manifests, and elements."""
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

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

