"""Integration tests for the full document ingestion orchestration."""
import tempfile
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from multi_agent_rag.services.agent_01_document_ingestion.app.core.processing_orchestrator import (
    ProcessingOrchestrator,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.job_schema import (
    ProcessingJobCreate,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
    ArtifactRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    Base,
    DocumentModel,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.job_repository import (
    SyncJobRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.object_storage import (
    LocalDiskStorage,
)
from multi_agent_rag.shared.common.constants import DocumentStatus, ProcessingStage


def test_orchestrator_pipeline_end_to_end():
    # 1. Setup in-memory sqlite engine
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    with tempfile.TemporaryDirectory() as tmp_dir:
        storage = LocalDiskStorage(base_dir=Path(tmp_dir))
        artifact_repo = ArtifactRepository(storage=storage)
        orchestrator = ProcessingOrchestrator(artifact_repo=artifact_repo)

        # Create sample text file
        doc_path = Path(tmp_dir) / "sample.html"
        doc_path.write_text("<h1>Annual Report</h1><p>Financial earnings rose by 25% this quarter.</p>")

        doc_id = "test-doc-123"
        job_id = "test-job-123"
        tenant_id = "tenant-alpha"

        with Session() as session:
            # Create document record
            doc_record = DocumentModel(
                id=doc_id,
                tenant_id=tenant_id,
                version=1,
                file_name="sample.html",
                file_hash="hash123",
                mime_type="text/html",
                file_size_bytes=doc_path.stat().st_size,
                status=DocumentStatus.RECEIVED.value,
                raw_storage_path=str(doc_path),
            )
            session.add(doc_record)
            session.commit()

            # Create initial job
            SyncJobRepository.create(
                session,
                ProcessingJobCreate(
                    job_id=job_id,
                    document_id=doc_id,
                    tenant_id=tenant_id,
                    stage=ProcessingStage.INGESTION,
                    status=DocumentStatus.RECEIVED,
                ),
            )

            # Execute orchestrator
            manifest = orchestrator.process_document(
                db_session=session,
                job_id=job_id,
                document_id=doc_id,
                tenant_id=tenant_id,
                file_path=doc_path,
                mime_type="text/html",
            )

            # Assert manifest properties
            assert manifest.document_id == doc_id
            assert manifest.tenant_id == tenant_id
            assert manifest.total_pages == 1
            assert len(manifest.elements) >= 2
            assert manifest.quality_metrics.total_characters > 0

            # Verify manifest saved in artifact storage
            saved_manifest = artifact_repo.get_manifest(tenant_id, doc_id)
            assert saved_manifest is not None
            assert saved_manifest.document_id == doc_id

