"""Processing status and job telemetry endpoints."""
import uuid
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from multi_agent_rag.services.agent_01_document_ingestion.app.dependencies import (
    get_auth,
    get_db,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.job_schema import (
    ProcessingJobCreate,
    ProcessingJobResponse,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.access_control import (
    AuthContext,
    UserRole,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import JobModel
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.document_repository import (
    DocumentRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.job_repository import (
    JobRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.extraction_tasks import (
    process_document_task,
)
from multi_agent_rag.shared.common.constants import DocumentStatus, ProcessingStage

router = APIRouter(prefix="/processing", tags=["Processing"])


async def _build_job_response(db: AsyncSession, job: JobModel, tenant_id: str) -> ProcessingJobResponse:
    doc = await DocumentRepository.get_by_id(db, document_id=job.document_id, tenant_id=tenant_id)
    doc_info = None
    if doc:
        doc_info = {
            "id": doc.id,
            "file_name": doc.file_name,
            "file_size_bytes": doc.file_size_bytes,
            "mime_type": doc.mime_type,
            "file_hash": doc.file_hash,
            "version": doc.version,
            "pipeline_type": doc.pipeline_type,
            "total_pages": doc.total_pages,
            "status": doc.status,
            "manifest_storage_path": doc.manifest_storage_path,
            "raw_storage_path": doc.raw_storage_path,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
            "custom_metadata": doc.custom_metadata,
        }

    return ProcessingJobResponse(
        job_id=job.id,
        document_id=job.document_id,
        tenant_id=job.tenant_id,
        status=job.status,
        stage=job.stage,
        progress_percentage=job.progress_percentage,
        current_step=job.current_step,
        error_message=job.error_message,
        execution_logs=job.execution_logs or [],
        step_telemetry=job.step_telemetry or {},
        error_details=job.error_details,
        downstream_event=job.downstream_event,
        document_info=doc_info,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


@router.get("/latest", response_model=ProcessingJobResponse | None, summary="Get latest processing job for tenant")
async def get_latest_job(
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
) -> ProcessingJobResponse | None:
    """Returns telemetry and logs for the most recent document ingestion job under current tenant."""
    job = await JobRepository.get_latest_for_tenant(db, tenant_id=auth.tenant_id)
    if not job:
        return None
    return await _build_job_response(db, job, auth.tenant_id)


@router.get("/document/{document_id}", response_model=ProcessingJobResponse | None, summary="Get job by document ID")
async def get_job_by_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
) -> ProcessingJobResponse | None:
    """Returns processing job details associated with a document."""
    job = await JobRepository.get_by_document_id(db, document_id=document_id, tenant_id=auth.tenant_id)
    if not job:
        return None
    return await _build_job_response(db, job, auth.tenant_id)


@router.get("/jobs/{job_id}", response_model=ProcessingJobResponse, summary="Check processing job status")
async def get_job_status(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
) -> ProcessingJobResponse:
    """Returns live percentage progress, current stage, and error details of a processing task."""
    job = await JobRepository.get_by_id(db, job_id=job_id, tenant_id=auth.tenant_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Processing job not found")

    return await _build_job_response(db, job, auth.tenant_id)


@router.post("/reprocess/{document_id}", status_code=status.HTTP_202_ACCEPTED, summary="Reprocess document")
async def reprocess_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    auth: AuthContext = Depends(get_auth),
):
    """Re-enqueues an existing document for full re-extraction."""
    if auth.role not in (UserRole.ADMIN, UserRole.SUPER_ADMIN, UserRole.EDITOR):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only Company Admins and Super Admins can reprocess documents.",
        )
    doc = await DocumentRepository.get_by_id(db, document_id=document_id, tenant_id=auth.tenant_id)
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    job_id = f"job_{uuid.uuid4().hex[:16]}"
    job_payload = ProcessingJobCreate(
        job_id=job_id,
        document_id=doc.id,
        tenant_id=auth.tenant_id,
        stage=ProcessingStage.INGESTION,
        status=DocumentStatus.RECEIVED,
        progress_percentage=0.0,
    )
    await JobRepository.create(db, job_payload)
    await db.commit()

    from backend.api.upload_routes import run_in_process_task
    dispatched = False
    try:
        process_document_task.delay(
            job_id=job_id,
            document_id=doc.id,
            tenant_id=auth.tenant_id,
            file_path_str=doc.raw_storage_path,
            mime_type=doc.mime_type,
        )
        dispatched = True
    except Exception as e:
        logger.warning("Could not enqueue Celery reprocess task (%s). Falling back to background executor.", e)

    if not dispatched:
        background_tasks.add_task(
            run_in_process_task,
            job_id=job_id,
            document_id=doc.id,
            tenant_id=auth.tenant_id,
            file_path_str=doc.raw_storage_path,
            mime_type=doc.mime_type,
        )

    return {"message": "Document re-processing scheduled", "job_id": job_id, "document_id": doc.id}

