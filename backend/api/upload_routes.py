"""Upload API endpoint receiving and registering candidate documents."""
import os
import shutil
import uuid
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.core.document_registry import (
    DocumentRegistry,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.core.file_validator import FileValidator
from multi_agent_rag.services.agent_01_document_ingestion.app.dependencies import (
    get_auth,
    get_db,
    get_file_validator,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.document_schema import (
    DocumentUploadResponse,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.job_schema import (
    ProcessingJobCreate,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.access_control import (
    AuthContext,
    UserRole,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.tenant_isolation import (
    TenantIsolationManager,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.document_repository import (
    DocumentRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.job_repository import (
    JobRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.extraction_tasks import (
    process_document_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.utils.file_hash import (
    calculate_file_hash,
    calculate_normalized_content_hash,
)
from multi_agent_rag.shared.common.constants import DocumentStatus, ProcessingStage
from multi_agent_rag.shared.common.errors import (
    MalwareDetectedError,
    UnsupportedFileTypeError,
    ValidationError,
)

router = APIRouter(prefix="/upload", tags=["Upload"])


def run_in_process_task(job_id: str, document_id: str, tenant_id: str, file_path_str: str, mime_type: str):
    """Executes document ingestion and Agent 02 enrichment in a background worker thread."""
    from pathlib import Path
    from multi_agent_rag.services.agent_01_document_ingestion.app.core.processing_orchestrator import ProcessingOrchestrator
    from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import SyncSessionLocal
    
    logger.info("Executing background task for job %s, doc %s", job_id, document_id)
    orchestrator = ProcessingOrchestrator()
    with SyncSessionLocal() as session:
        try:
            manifest = orchestrator.process_document(
                db_session=session,
                job_id=job_id,
                document_id=document_id,
                tenant_id=tenant_id,
                file_path=Path(file_path_str),
                mime_type=mime_type,
            )
            logger.info("Background task finished successfully: doc %s, pages %d", document_id, manifest.total_pages)
        except Exception as exc:
            logger.error("Background task failed for doc %s: %s", document_id, exc, exc_info=True)


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document for ingestion",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Document file to ingest"),
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
    validator: FileValidator = Depends(get_file_validator),
) -> DocumentUploadResponse:
    """Accepts document upload, validates integrity, registers record, and triggers async processing."""
    if auth.role not in (UserRole.ADMIN, UserRole.SUPER_ADMIN, UserRole.EDITOR):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only Company Admins and Super Admins can upload company documents.",
        )
    tenant_id = auth.tenant_id
    original_filename = file.filename or "uploaded_document"

    # 1. Prepare tenant-isolated upload directory
    tenant_upload_dir = TenantIsolationManager.get_tenant_upload_dir(settings.uploads_path, tenant_id)
    temp_target_path = tenant_upload_dir / f"temp_{uuid.uuid4().hex}_{original_filename}"

    # 2. Stream uploaded file to disk
    try:
        with open(temp_target_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error("Failed to stream uploaded file: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not persist upload: {e}",
        )
    finally:
        await file.close()

    # 3. Validate file (size, extension, magic bytes, corruption, malware)
    try:
        detected_mime = validator.validate(temp_target_path, original_filename=original_filename)
    except (ValidationError, UnsupportedFileTypeError, MalwareDetectedError) as ve:
        if temp_target_path.exists():
            temp_target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "failed_agent": "agent_01_document_ingestion",
                "failed_step": "Step 1: Security & File Integrity Check",
                "error_type": ve.__class__.__name__,
                "error_message": str(ve),
                "remediation_advice": "Upload an approved, non-corrupted document format (.pdf, .docx, .xlsx, .csv, .txt, .html, .png, .jpg) with matching magic bytes and below 100MB.",
            },
        )
    except Exception as exc:
        if temp_target_path.exists():
            temp_target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "failed_agent": "agent_01_document_ingestion",
                "failed_step": "Step 1: Security & File Integrity Check",
                "error_type": exc.__class__.__name__,
                "error_message": str(exc),
                "remediation_advice": "Check server storage permissions or re-attempt upload.",
            },
        )

    # 4. Compute hashes & enforce tenant-scoped duplicate document rules (even under different filenames)
    file_hash = calculate_file_hash(temp_target_path)
    content_hash = calculate_normalized_content_hash(temp_target_path, mime_type=detected_mime)
    dup_doc, dup_reason = await DocumentRepository.find_duplicate(
        db,
        tenant_id=tenant_id,
        file_hash=file_hash,
        content_hash=content_hash,
    )
    if dup_doc is not None:
        if temp_target_path.exists():
            temp_target_path.unlink()
        reason_label = (
            "identical binary content (SHA-256 match)"
            if dup_reason == "binary_hash"
            else "identical normalized text content"
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "failed_agent": "agent_01_document_ingestion",
                "failed_step": "Rule Check: Duplicate Document Prevention",
                "error_type": "DuplicateDocumentError",
                "match_type": dup_reason,
                "existing_document_id": dup_doc.id,
                "existing_file_name": dup_doc.file_name,
                "error_message": (
                    f"Duplicate document rejected: '{original_filename}' has {reason_label} "
                    f"matching existing company document '{dup_doc.file_name}' (ID: {dup_doc.id})."
                ),
                "remediation_advice": "Open or reprocess the existing document from Document Catalog, or upload a file with genuinely new content.",
            },
        )

    file_size_bytes = temp_target_path.stat().st_size
    perm_filename = f"{file_hash}_{original_filename}"
    perm_file_path = tenant_upload_dir / perm_filename

    if perm_file_path.exists():
        temp_target_path.unlink()
    else:
        temp_target_path.rename(perm_file_path)

    # 5. Register document in repository (recording normalized content hash)
    custom_meta = {"content_hash": content_hash} if content_hash else {}
    doc = await DocumentRegistry.register_document(
        session=db,
        tenant_id=tenant_id,
        filename=original_filename,
        file_hash=file_hash,
        mime_type=detected_mime,
        file_size_bytes=file_size_bytes,
        raw_storage_path=str(perm_file_path),
        custom_metadata=custom_meta,
    )

    # 6. Create background processing job record
    job_id = f"job_{uuid.uuid4().hex[:16]}"
    job_payload = ProcessingJobCreate(
        job_id=job_id,
        document_id=doc.id,
        tenant_id=tenant_id,
        stage=ProcessingStage.INGESTION,
        status=DocumentStatus.RECEIVED,
        progress_percentage=0.0,
    )
    await JobRepository.create(db, job_payload)
    await db.commit()

    # 7. Queue async processing (Celery if broker is reachable, else immediate background task)
    dispatched = False
    try:
        process_document_task.delay(
            job_id=job_id,
            document_id=doc.id,
            tenant_id=tenant_id,
            file_path_str=str(perm_file_path),
            mime_type=detected_mime,
        )
        logger.info("Enqueued Celery job %s for document %s", job_id, doc.id)
        dispatched = True
    except Exception as e:
        logger.warning("Celery broker unavailable (%s). Falling back to background executor.", e)

    if not dispatched:
        background_tasks.add_task(
            run_in_process_task,
            job_id=job_id,
            document_id=doc.id,
            tenant_id=tenant_id,
            file_path_str=str(perm_file_path),
            mime_type=detected_mime,
        )

    return DocumentUploadResponse(
        document_id=doc.id,
        job_id=job_id,
        tenant_id=tenant_id,
        file_name=original_filename,
        file_size_bytes=file_size_bytes,
        mime_type=detected_mime,
        file_hash=file_hash,
        status=DocumentStatus.RECEIVED,
    )

