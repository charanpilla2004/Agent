"""Upload API endpoint receiving and registering candidate documents."""
import os
import shutil
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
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
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.tenant_isolation import (
    TenantIsolationManager,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.job_repository import (
    JobRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.extraction_tasks import (
    process_document_task,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.utils.file_hash import (
    calculate_file_hash,
)
from multi_agent_rag.shared.common.constants import DocumentStatus, ProcessingStage
from multi_agent_rag.shared.common.errors import ValidationError

router = APIRouter(prefix="/upload", tags=["Upload"])


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document for ingestion",
)
async def upload_document(
    file: UploadFile = File(..., description="Document file to ingest"),
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
    validator: FileValidator = Depends(get_file_validator),
) -> DocumentUploadResponse:
    """Accepts document upload, validates integrity, registers record, and triggers async processing."""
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

    # 3. Validate file (size, signature, malware)
    try:
        detected_mime = validator.validate(temp_target_path, original_filename=original_filename)
    except ValidationError as ve:
        if temp_target_path.exists():
            temp_target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "failed_agent": "agent_01_document_ingestion",
                "failed_step": "Step 1: Security & File Integrity Check",
                "error_type": "ValidationError",
                "error_message": str(ve),
                "remediation_advice": "Upload an approved document format (.pdf, .docx, .xlsx, .csv, .html, .png, .jpg) with matching magic bytes and below 100MB.",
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

    # 4. Compute file hash & rename permanently
    file_hash = calculate_file_hash(temp_target_path)
    file_size_bytes = temp_target_path.stat().st_size
    perm_filename = f"{file_hash}_{original_filename}"
    perm_file_path = tenant_upload_dir / perm_filename

    if perm_file_path.exists():
        temp_target_path.unlink()
    else:
        temp_target_path.rename(perm_file_path)

    # 5. Register document in repository
    doc = await DocumentRegistry.register_document(
        session=db,
        tenant_id=tenant_id,
        filename=original_filename,
        file_hash=file_hash,
        mime_type=detected_mime,
        file_size_bytes=file_size_bytes,
        raw_storage_path=str(perm_file_path),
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

    # 7. Queue async Celery task
    try:
        process_document_task.delay(
            job_id=job_id,
            document_id=doc.id,
            tenant_id=tenant_id,
            file_path_str=str(perm_file_path),
            mime_type=detected_mime,
        )
        logger.info("Enqueued Celery job %s for document %s", job_id, doc.id)
    except Exception as e:
        logger.warning("Celery broker unavailable (%s). Task queued in database.", e)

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

