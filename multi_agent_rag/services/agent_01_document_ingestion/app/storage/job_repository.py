"""Repository for tracking asynchronous Celery processing jobs."""
from datetime import datetime, timezone
from typing import Any
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.job_schema import ProcessingJobCreate
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import JobModel
from multi_agent_rag.shared.common.constants import DocumentStatus, ProcessingStage


class JobRepository:
    """Async repository for processing job status."""

    @staticmethod
    async def create(session: AsyncSession, job_data: ProcessingJobCreate) -> JobModel:
        job = JobModel(
            id=job_data.job_id,
            document_id=job_data.document_id,
            tenant_id=job_data.tenant_id,
            status=job_data.status.value,
            stage=job_data.stage.value,
            progress_percentage=job_data.progress_percentage,
        )
        session.add(job)
        await session.flush()
        return job

    @staticmethod
    async def get_by_id(session: AsyncSession, job_id: str, tenant_id: str | None = None) -> JobModel | None:
        stmt = select(JobModel).where(JobModel.id == job_id)
        if tenant_id and tenant_id != "master_admin":
            stmt = stmt.where(JobModel.tenant_id == tenant_id)
        result = await session.execute(stmt)
        return result.scalars().first()

    @staticmethod
    async def get_latest_for_tenant(session: AsyncSession, tenant_id: str) -> JobModel | None:
        stmt = select(JobModel).where(JobModel.tenant_id == tenant_id).order_by(JobModel.created_at.desc())
        result = await session.execute(stmt)
        return result.scalars().first()

    @staticmethod
    async def get_by_document_id(session: AsyncSession, document_id: str, tenant_id: str | None = None) -> JobModel | None:
        stmt = select(JobModel).where(JobModel.document_id == document_id)
        if tenant_id and tenant_id != "master_admin":
            stmt = stmt.where(JobModel.tenant_id == tenant_id)
        stmt = stmt.order_by(JobModel.created_at.desc())
        result = await session.execute(stmt)
        return result.scalars().first()


class SyncJobRepository:
    """Synchronous repository methods for Celery workers."""

    @staticmethod
    def create(session: Session, job_data: ProcessingJobCreate) -> JobModel:
        job = JobModel(
            id=job_data.job_id,
            document_id=job_data.document_id,
            tenant_id=job_data.tenant_id,
            status=job_data.status.value,
            stage=job_data.stage.value,
            progress_percentage=job_data.progress_percentage,
        )
        session.add(job)
        session.commit()
        return job

    @staticmethod
    def get_by_id(session: Session, job_id: str) -> JobModel | None:
        stmt = select(JobModel).where(JobModel.id == job_id)
        return session.execute(stmt).scalars().first()

    @staticmethod
    def update_progress(
        session: Session,
        job_id: str,
        status: DocumentStatus | None = None,
        stage: ProcessingStage | None = None,
        progress_percentage: float | None = None,
        current_step: str | None = None,
        error_message: str | None = None,
        new_log: dict[str, Any] | None = None,
        telemetry_update: dict[str, Any] | None = None,
        error_details: dict[str, Any] | None = None,
        downstream_event: dict[str, Any] | None = None,
        new_logs: list[dict[str, Any]] | None = None,
    ) -> None:
        import time
        from sqlalchemy.exc import OperationalError

        for attempt in range(4):
            try:
                stmt = select(JobModel).where(JobModel.id == job_id)
                job = session.execute(stmt).scalars().first()
                if not job:
                    return

                job.updated_at = datetime.now(timezone.utc)
                if status:
                    job.status = status.value
                if stage:
                    job.stage = stage.value
                if progress_percentage is not None:
                    job.progress_percentage = progress_percentage
                if current_step is not None:
                    job.current_step = current_step
                if error_message is not None:
                    job.error_message = error_message
                if new_log is not None or new_logs:
                    logs = list(job.execution_logs or [])
                    if new_log is not None:
                        logs.append(new_log)
                    if new_logs:
                        logs.extend(new_logs)
                    job.execution_logs = logs
                if telemetry_update is not None:
                    telem = dict(job.step_telemetry or {})
                    telem.update(telemetry_update)
                    job.step_telemetry = telem
                if error_details is not None:
                    job.error_details = error_details
                if downstream_event is not None:
                    job.downstream_event = downstream_event

                session.commit()
                return
            except OperationalError:
                session.rollback()
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
            except Exception:
                session.rollback()
                raise

