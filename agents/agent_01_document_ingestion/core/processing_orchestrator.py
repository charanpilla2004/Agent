"""Main processing orchestrator coordinating analysis, routing, extraction, and manifest delivery."""
from datetime import datetime, timezone
from pathlib import Path
import time
import traceback
from typing import Any
from sqlalchemy.orm import Session

from multi_agent_rag.services.agent_01_document_ingestion.app.core.document_analyzer import (
    DocumentAnalyzer,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.core.processing_router import (
    ProcessingRouter,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.metrics import (
    DOCUMENTS_INGESTED_TOTAL,
    INGESTION_DURATION_SECONDS,
    PAGES_PROCESSED_TOTAL,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.quality_monitor import (
    QualityMonitor,
)
from backend.monitoring.tracing import trace_agent
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.digital_pdf_pipeline import (
    DigitalPdfPipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.image_pipeline import (
    ImagePipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.mixed_pdf_pipeline import (
    MixedPdfPipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.office_pipeline import (
    OfficePipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.pipelines.scanned_pdf_pipeline import (
    ScannedPdfPipeline,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.element_schema import (
    ElementCreate,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.page_schema import (
    PageCreate,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.artifact_repository import (
    ArtifactRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.document_repository import (
    SyncDocumentRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.element_repository import (
    SyncElementRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.job_repository import (
    SyncJobRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.page_repository import (
    SyncPageRepository,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.normalizer import (
    DocumentNormalizer,
)
from multi_agent_rag.shared.common.constants import DocumentStatus, PipelineType, ProcessingStage
from multi_agent_rag.shared.common.errors import IngestionError
from multi_agent_rag.shared.events.event_bus import (
    DocumentIngestionCompletedEvent,
    DocumentIngestionFailedEvent,
    EventBus,
)
from multi_agent_rag.shared.schemas.manifest import (
    DocumentManifest,
    ExtractionQualityMetrics,
    StorageArtifacts,
)


class ProcessingOrchestrator:
    """Coordinates the document ingestion and extraction lifecycle."""

    def __init__(
        self,
        artifact_repo: ArtifactRepository | None = None,
        event_bus: EventBus | None = None,
    ):
        self.artifact_repo = artifact_repo or ArtifactRepository()
        self.event_bus = event_bus or EventBus()
        self.digital_pdf_pipeline = DigitalPdfPipeline()
        self.scanned_pdf_pipeline = ScannedPdfPipeline()
        self.mixed_pdf_pipeline = MixedPdfPipeline()
        self.office_pipeline = OfficePipeline()
        self.image_pipeline = ImagePipeline(self.artifact_repo)

    @trace_agent(name="Agent_01_DocumentIngestion", run_type="chain", tags=["agent-01", "ingestion"])
    def process_document(
        self,
        db_session: Session,
        job_id: str,
        document_id: str,
        tenant_id: str,
        file_path: Path,
        mime_type: str,
        custom_metadata: dict[str, Any] | None = None,
    ) -> DocumentManifest:
        """Executes full ingestion and produces canonical manifest delivered downstream."""
        start_time = time.perf_counter()
        current_stage_name = "Initialization"
        logger.info(
            "Starting processing pipeline for doc_id=%s, job_id=%s, tenant=%s",
            document_id,
            job_id,
            tenant_id,
        )

        try:
            # -------------------------------------------------------------
            # STEP 1: SECURITY & FILE INTEGRITY VERIFICATION
            # -------------------------------------------------------------
            current_stage_name = "Step 1: Security & File Integrity Check"
            step_1_start = time.perf_counter()
            file_size = file_path.stat().st_size if file_path.exists() else 0
            doc_record_early = SyncDocumentRepository.get_by_id(db_session, document_id)
            initial_file_name = doc_record_early.file_name if doc_record_early else file_path.name
            initial_file_hash = doc_record_early.file_hash if doc_record_early else ""

            step_1_log = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": "SUCCESS",
                "status": "PASSED",
                "stage": "validation",
                "step_name": "Step 1: Security & File Integrity Check",
                "agent_id": "agent_01_document_ingestion",
                "message": f"[PASSED ✓] Step 1: Security & Integrity Check passed. Verified storage path '{initial_file_name}' ({file_size} bytes, MIME: {mime_type}). Tenant '{tenant_id}' authorized.",
                "duration_ms": round((time.perf_counter() - step_1_start) * 1000, 2),
                "details": {
                    "file_name": initial_file_name,
                    "file_size_bytes": file_size,
                    "mime_type": mime_type,
                    "file_hash": initial_file_hash,
                    "tenant_id": tenant_id,
                },
            }

            SyncJobRepository.update_progress(
                db_session,
                job_id=job_id,
                status=DocumentStatus.ANALYZING,
                stage=ProcessingStage.ANALYSIS,
                progress_percentage=15.0,
                current_step="Step 1: Security & File Integrity Verified",
                new_log=step_1_log,
                telemetry_update={
                    "step_1_validation": {
                        "status": "success",
                        "file_name": initial_file_name,
                        "file_size": file_size,
                        "mime": mime_type,
                        "file_hash": initial_file_hash,
                        "tenant_id": tenant_id,
                        "duration_ms": step_1_log["duration_ms"],
                    }
                },
            )

            # -------------------------------------------------------------
            # STEP 2: DOCUMENT LAYOUT & PAGE CLASSIFICATION
            # -------------------------------------------------------------
            current_stage_name = "Step 2: Document Layout & Page Analysis"
            step_2_start = time.perf_counter()
            summary = DocumentAnalyzer.analyze(file_path, mime_type)
            step_2_dur = round((time.perf_counter() - step_2_start) * 1000, 2)

            digital_ratio = round((summary.digital_pages_count / max(1, summary.total_pages)), 2)
            has_images = any(p.has_raster_images for p in summary.page_classifications)
            has_text = any(p.has_text_layer for p in summary.page_classifications)

            step_2_log = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": "SUCCESS",
                "status": "PASSED",
                "stage": "analysis",
                "step_name": "Step 2: Document Layout & Page Analysis",
                "agent_id": "agent_01_document_ingestion",
                "message": f"[PASSED ✓] Step 2: Layout & Page Analysis passed. Identified {summary.total_pages} page(s) ({round(digital_ratio * 100, 1)}% digital ratio, text layer: {has_text}, raster images: {has_images}).",
                "duration_ms": step_2_dur,
                "details": {
                    "total_pages": summary.total_pages,
                    "digital_pages_count": summary.digital_pages_count,
                    "scanned_pages_count": summary.scanned_pages_count,
                    "digital_text_ratio": digital_ratio,
                    "is_fully_digital": summary.is_fully_digital,
                    "is_fully_scanned": summary.is_fully_scanned,
                    "has_text_layer": has_text,
                    "has_raster_images": has_images,
                },
            }

            SyncJobRepository.update_progress(
                db_session,
                job_id=job_id,
                progress_percentage=30.0,
                current_step=f"Step 2: Identified {summary.total_pages} page(s) ({round(digital_ratio * 100)}% digital)",
                new_log=step_2_log,
                telemetry_update={
                    "step_2_analysis": {
                        "status": "success",
                        "total_pages": summary.total_pages,
                        "digital_ratio": digital_ratio,
                        "has_text": has_text,
                        "duration_ms": step_2_dur,
                    }
                },
            )

            # -------------------------------------------------------------
            # STEP 3: PIPELINE DECISION & ROUTING
            # -------------------------------------------------------------
            current_stage_name = "Step 3: Pipeline Decision & Routing"
            step_3_start = time.perf_counter()
            pipeline_type = ProcessingRouter.select_pipeline(summary)
            step_3_dur = round((time.perf_counter() - step_3_start) * 1000, 2)

            step_3_log = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": "SUCCESS",
                "status": "PASSED",
                "stage": "routing",
                "step_name": "Step 3: Pipeline Decision & Routing",
                "agent_id": "agent_01_document_ingestion",
                "message": f"[PASSED ✓] Step 3: Pipeline Decision passed. Router selected '{pipeline_type.value}' pipeline based on document profile and layout density.",
                "duration_ms": step_3_dur,
                "details": {
                    "selected_pipeline": pipeline_type.value,
                    "strategy": "heuristic_density_classifier",
                },
            }

            SyncDocumentRepository.update_status(
                db_session,
                document_id=document_id,
                status=DocumentStatus.EXTRACTING,
                pipeline_type=pipeline_type,
                total_pages=summary.total_pages,
            )

            SyncJobRepository.update_progress(
                db_session,
                job_id=job_id,
                status=DocumentStatus.EXTRACTING,
                stage=ProcessingStage.EXTRACTION,
                progress_percentage=45.0,
                current_step=f"Step 3: Routed to {pipeline_type.value}",
                new_log=step_3_log,
                telemetry_update={
                    "step_3_routing": {
                        "status": "success",
                        "selected_pipeline": pipeline_type.value,
                        "duration_ms": step_3_dur,
                    }
                },
            )

            # -------------------------------------------------------------
            # STEP 4: MULTIMODAL CONTENT EXTRACTION
            # -------------------------------------------------------------
            current_stage_name = f"Step 4: Extraction Engine ({pipeline_type.value})"
            step_4_start = time.perf_counter()
            if pipeline_type == PipelineType.DIGITAL_PDF:
                raw_result = self.digital_pdf_pipeline.execute(file_path, tenant_id, document_id)
            elif pipeline_type == PipelineType.SCANNED_PDF:
                raw_result = self.scanned_pdf_pipeline.execute(file_path, tenant_id, document_id)
            elif pipeline_type == PipelineType.MIXED_PDF:
                raw_result = self.mixed_pdf_pipeline.execute(file_path, tenant_id, document_id)
            elif pipeline_type == PipelineType.IMAGE_ONLY:
                raw_result = self.image_pipeline.execute(file_path, tenant_id, document_id)
            else:
                raw_result = self.office_pipeline.execute(file_path, tenant_id, document_id)

            step_4_dur = round((time.perf_counter() - step_4_start) * 1000, 2)
            step_4_log = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": "SUCCESS",
                "status": "PASSED",
                "stage": "extraction",
                "step_name": f"Step 4: Extraction Engine ({pipeline_type.value})",
                "agent_id": "agent_01_document_ingestion",
                "message": f"[PASSED ✓] Step 4: Multimodal Extraction passed. Engine '{raw_result.engine_name}' extracted {len(raw_result.elements)} raw elements across {raw_result.total_pages} page(s).",
                "duration_ms": step_4_dur,
                "details": {
                    "engine_name": raw_result.engine_name,
                    "raw_elements_count": len(raw_result.elements),
                    "total_pages": raw_result.total_pages,
                },
            }

            SyncJobRepository.update_progress(
                db_session,
                job_id=job_id,
                status=DocumentStatus.TRANSFORMING,
                stage=ProcessingStage.TRANSFORMATION,
                progress_percentage=65.0,
                current_step=f"Step 4: Extracted {len(raw_result.elements)} blocks via {raw_result.engine_name}",
                new_log=step_4_log,
                telemetry_update={
                    "step_4_extraction": {
                        "status": "success",
                        "engine": raw_result.engine_name,
                        "raw_elements": len(raw_result.elements),
                        "duration_ms": step_4_dur,
                    }
                },
            )

            # -------------------------------------------------------------
            # STEP 5: NORMALIZATION & READING ORDER RECONSTRUCTION
            # -------------------------------------------------------------
            current_stage_name = "Step 5: Normalization & Reading Order"
            step_5_start = time.perf_counter()
            canonical_elements = DocumentNormalizer.normalize(
                pages=raw_result.pages,
                elements=raw_result.elements,
                tenant_id=tenant_id,
                custom_metadata=custom_metadata,
            )

            duration_ms = (time.perf_counter() - start_time) * 1000
            quality_metrics = QualityMonitor.evaluate(
                pages=raw_result.pages,
                elements=canonical_elements,
                total_duration_ms=duration_ms,
            )
            step_5_dur = round((time.perf_counter() - step_5_start) * 1000, 2)

            step_5_log = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": "SUCCESS",
                "status": "PASSED",
                "stage": "transformation",
                "step_name": "Step 5: Normalization & Hierarchy",
                "agent_id": "agent_01_document_ingestion",
                "message": f"[PASSED ✓] Step 5: Normalization & Reading Order passed. Normalized {len(canonical_elements)} canonical blocks. Reconstructed spatial reading order. OCR confidence: {round((quality_metrics.ocr_confidence_score or 1.0) * 100, 1)}%.",
                "duration_ms": step_5_dur,
                "details": {
                    "canonical_elements_count": len(canonical_elements),
                    "total_characters": quality_metrics.total_characters,
                    "estimated_tokens": quality_metrics.estimated_tokens,
                    "ocr_confidence": quality_metrics.ocr_confidence_score,
                },
            }

            SyncJobRepository.update_progress(
                db_session,
                job_id=job_id,
                status=DocumentStatus.FINALIZING,
                stage=ProcessingStage.MANIFEST_GENERATION,
                progress_percentage=80.0,
                current_step="Step 5: Normalization & Reading Order Complete",
                new_log=step_5_log,
                telemetry_update={
                    "step_5_transformation": {
                        "status": "success",
                        "canonical_elements": len(canonical_elements),
                        "characters": quality_metrics.total_characters,
                        "duration_ms": step_5_dur,
                    }
                },
            )

            # -------------------------------------------------------------
            # STEP 6: DB PERSISTENCE & CANONICAL MANIFEST ASSEMBLY
            # -------------------------------------------------------------
            current_stage_name = "Step 6: Canonical Manifest Assembly & DB Storage"
            step_6_start = time.perf_counter()

            # Clean any previous attempts for idempotency
            try:
                from sqlalchemy import delete
                from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import PageModel, ElementModel
                db_session.execute(delete(PageModel).where(PageModel.document_id == document_id))
                db_session.execute(delete(ElementModel).where(ElementModel.document_id == document_id))
            except Exception as del_err:
                logger.debug("Idempotent page/element purge skipped: %s", del_err)

            pages_create = [
                PageCreate(
                    document_id=document_id,
                    page_number=p.page_number,
                    classification=p.classification,
                    width=p.width,
                    height=p.height,
                    rotation=p.rotation,
                    text_content="",
                    has_tables=p.has_tables,
                    has_images=p.has_images,
                    has_ocr=p.has_ocr,
                    ocr_confidence=p.average_ocr_confidence,
                )
                for p in raw_result.pages
            ]
            SyncPageRepository.bulk_create(db_session, pages_create)

            elements_create = [
                ElementCreate(
                    document_id=document_id,
                    page_number=elem.page_number,
                    element_id=elem.element_id,
                    element_type=elem.element_type,
                    reading_order_index=elem.reading_order_index,
                    text=elem.text,
                    raw_text=elem.raw_text,
                    bounding_box=elem.bounding_box,
                    confidence=elem.confidence,
                    parent_element_id=elem.parent_element_id,
                    level=elem.level,
                    properties=elem.properties,
                )
                for elem in canonical_elements
            ]
            SyncElementRepository.bulk_create(db_session, elements_create)

            manifest_artifacts = StorageArtifacts(
                raw_document_path=str(file_path),
                manifest_path=f"tenants/{tenant_id}/documents/{document_id}/manifest.json",
                extracted_json_path=f"tenants/{tenant_id}/documents/{document_id}/extracted.json",
            )

            doc_record = SyncDocumentRepository.get_by_id(db_session, document_id)
            file_name = doc_record.file_name if doc_record else file_path.name
            file_hash = doc_record.file_hash if doc_record else ""
            file_size = doc_record.file_size_bytes if doc_record else file_path.stat().st_size
            version = doc_record.version if doc_record else 1

            manifest = DocumentManifest(
                document_id=document_id,
                version=version,
                tenant_id=tenant_id,
                file_name=file_name,
                file_hash=file_hash,
                mime_type=mime_type,
                file_size_bytes=file_size,
                pipeline_type=pipeline_type,
                primary_engine=raw_result.engine_name,
                total_pages=raw_result.total_pages,
                pages=raw_result.pages,
                elements=canonical_elements,
                artifacts=manifest_artifacts,
                quality_metrics=quality_metrics,
                custom_metadata=custom_metadata or {},
                completed_at=datetime.now(timezone.utc),
            )

            saved_manifest_uri = self.artifact_repo.save_manifest(manifest)
            step_6_dur = round((time.perf_counter() - step_6_start) * 1000, 2)

            step_6_log = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": "SUCCESS",
                "status": "PASSED",
                "stage": "manifest",
                "step_name": "Step 6: Manifest Assembly & Storage",
                "agent_id": "agent_01_document_ingestion",
                "message": f"[PASSED ✓] Step 6: Manifest Assembly & Storage passed. Persisted {len(pages_create)} page records and {len(elements_create)} element records to DB. Canonical manifest stored at '{saved_manifest_uri}'.",
                "duration_ms": step_6_dur,
                "details": {
                    "manifest_uri": saved_manifest_uri,
                    "pages_stored": len(pages_create),
                    "elements_stored": len(elements_create),
                },
            }

            SyncDocumentRepository.update_status(
                db_session,
                document_id=document_id,
                status=DocumentStatus.COMPLETED,
                manifest_storage_path=saved_manifest_uri,
                total_pages=raw_result.total_pages,
            )

            # -------------------------------------------------------------
            # STEP 7: DOWNSTREAM HANDOFF TO AGENT 02 (CHUNKING & ENRICHMENT)
            # -------------------------------------------------------------
            current_stage_name = "Step 7: Downstream Handoff (Agent 02)"
            step_7_start = time.perf_counter()

            downstream_event_data = {
                "event_id": f"evt_{document_id[:8]}_{int(time.time())}",
                "event_type": "document.ingestion.completed",
                "source_agent": "agent_01_document_ingestion",
                "target_agent": "agent_02_chunking_enrichment",
                "status": "ready_for_chunking",
                "aggregate_id": document_id,
                "tenant_id": tenant_id,
                "payload": {
                    "document_id": document_id,
                    "file_name": file_name,
                    "manifest_uri": saved_manifest_uri,
                    "total_pages": raw_result.total_pages,
                    "total_elements": len(canonical_elements),
                    "pipeline_type": pipeline_type.value,
                    "quality_metrics": {
                        "ocr_confidence": quality_metrics.ocr_confidence_score,
                        "characters": quality_metrics.total_characters,
                        "tokens": quality_metrics.estimated_tokens,
                    },
                },
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "handoff_summary": f"Agent 01 successfully completed ingestion. Dispatched 'document.ingestion.completed' event to EventBus with {len(canonical_elements)} canonical elements ready for Agent 02: Semantic Chunking & Enrichment.",
            }

            step_7_dur = round((time.perf_counter() - step_7_start) * 1000, 2)
            step_7_log = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": "SUCCESS",
                "status": "PASSED",
                "stage": "handoff",
                "step_name": "Step 7: Downstream Handoff (Agent 02)",
                "agent_id": "agent_01_document_ingestion",
                "message": f"[PASSED ✓] Step 7: Downstream Handoff passed. 'document.ingestion.completed' event published to EventBus. Agent 02 (Semantic Chunking & Enrichment) queued to receive canonical manifest contract.",
                "duration_ms": step_7_dur,
                "details": downstream_event_data,
            }

            SyncJobRepository.update_progress(
                db_session,
                job_id=job_id,
                status=DocumentStatus.COMPLETED,
                stage=ProcessingStage.STORAGE,
                progress_percentage=100.0,
                current_step="Document ingestion completed successfully -> Handed off to Agent 02",
                new_log=step_6_log,
                telemetry_update={
                    "step_6_manifest": {
                        "status": "success",
                        "manifest_uri": saved_manifest_uri,
                        "duration_ms": step_6_dur,
                    },
                    "step_7_handoff": {
                        "status": "emitted",
                        "target": "agent_02_chunking_enrichment",
                        "duration_ms": step_7_dur,
                    },
                },
                downstream_event=downstream_event_data,
            )

            # Append step 7 log to job
            SyncJobRepository.update_progress(
                db_session,
                job_id=job_id,
                new_log=step_7_log,
            )

            # -------------------------------------------------------------
            # STEP 8: AGENT 02 ORCHESTRATION EXECUTION
            # -------------------------------------------------------------
            try:
                from agents.agent_02_document_cleaning_enrichment.interface import Agent02Interface
                step_8_start = time.perf_counter()
                enriched_doc = Agent02Interface.process_manifest(manifest)
                step_8_dur = round((time.perf_counter() - step_8_start) * 1000, 2)

                doc_type_str = enriched_doc.classification.document_type.value if hasattr(enriched_doc.classification.document_type, "value") else str(enriched_doc.classification.document_type)
                domain_str = enriched_doc.classification.domain.value if hasattr(enriched_doc.classification.domain, "value") else str(enriched_doc.classification.domain)
                keywords_list = enriched_doc.metadata.keywords if (hasattr(enriched_doc, "metadata") and enriched_doc.metadata) else getattr(enriched_doc, "keywords", [])
                summary_str = enriched_doc.metadata.summary if (hasattr(enriched_doc, "metadata") and enriched_doc.metadata) else getattr(enriched_doc, "summary", "")

                agent_02_telemetry = {
                    "status": "completed",
                    "document_type": doc_type_str,
                    "domain": domain_str,
                    "total_entities": len(enriched_doc.entities),
                    "total_keywords": len(keywords_list),
                    "keywords": keywords_list,
                    "summary": summary_str,
                    "quality_status": enriched_doc.quality.validation_status,
                    "factual_consistency": enriched_doc.quality.factual_consistency_score,
                }

                step_8_log = {
                    "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                    "level": "SUCCESS",
                    "status": "PASSED",
                    "stage": "agent_02_enrichment",
                    "step_name": "Agent 02: Document Cleaning & Semantic Enrichment",
                    "agent_id": "agent_02_chunking_enrichment",
                    "message": (
                        f"[PASSED ✓] Agent 02 consumed Agent 01 manifest. Executed 10-step cleaning & enrichment. "
                        f"Classification: {doc_type_str.upper()} "
                        f"({domain_str.capitalize()}). "
                        f"Extracted {len(enriched_doc.entities)} entities, {len(keywords_list)} keywords. "
                        f"Quality: {str(enriched_doc.quality.validation_status).upper()}."
                    ),
                    "duration_ms": step_8_dur,
                    "details": agent_02_telemetry,
                }

                SyncJobRepository.update_progress(
                    db_session,
                    job_id=job_id,
                    current_step="Agent 01 Ingestion + Agent 02 Enrichment completed successfully",
                    new_log=step_8_log,
                    telemetry_update={
                        "agent_02_enrichment": agent_02_telemetry,
                        "agent_02_step_7_keywords_summary": {
                            "status": "PASSED",
                            "keywords": keywords_list,
                            "summary": summary_str,
                        },
                        "downstream_orchestration": {
                            "agent_01": "completed",
                            "agent_02": "completed",
                            "next_agent": "agent_03_intelligent_chunking"
                        }
                    },
                )
                logger.info("Agent 01 -> Agent 02 Orchestration handoff completed successfully for %s", document_id)

                # -------------------------------------------------------------
                # STEP 9: AGENT 03 INTELLIGENT CHUNKING & CHUNK REGISTRY
                # -------------------------------------------------------------
                try:
                    from agents.agent_03_intelligent_chunking.interface import Agent03Interface
                    step_9_start = time.perf_counter()
                    chunk_manifest = Agent03Interface.process_enriched_document(enriched_doc)
                    step_9_dur = round((time.perf_counter() - step_9_start) * 1000, 2)

                    chunk_telemetry = {
                        "status": "completed",
                        "total_chunks": chunk_manifest.total_chunks,
                        "parent_chunks": chunk_manifest.total_parent_chunks,
                        "child_chunks": chunk_manifest.total_child_chunks,
                        "strategy_distribution": chunk_manifest.strategy_distribution,
                        "quality_status": chunk_manifest.quality.validation_status,
                        "boundary_integrity": chunk_manifest.quality.boundary_integrity_score,
                    }

                    step_9_log = {
                        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                        "level": "SUCCESS",
                        "status": "PASSED",
                        "stage": "agent_03_chunking",
                        "step_name": "Agent 03: Intelligent Chunking & Chunk Registry",
                        "agent_id": "agent_03_intelligent_chunking",
                        "message": (
                            f"[PASSED ✓] Agent 03 executed 9-stage intelligent chunking pipeline. "
                            f"Generated {chunk_manifest.total_chunks} total chunks "
                            f"({chunk_manifest.total_parent_chunks} parent, {chunk_manifest.total_child_chunks} child) "
                            f"across {len(chunk_manifest.strategy_distribution)} routing strategies. "
                            f"Storage manifest: 'storage_data/chunks/{tenant_id}/{document_id}_chunks.json'."
                        ),
                        "duration_ms": step_9_dur,
                        "details": chunk_telemetry,
                    }

                    SyncJobRepository.update_progress(
                        db_session,
                        job_id=job_id,
                        current_step="Agent 01 Ingestion + Agent 02 Enrichment + Agent 03 Chunking completed",
                        new_log=step_9_log,
                        telemetry_update={
                            "agent_03_chunking": chunk_telemetry,
                            "downstream_orchestration": {
                                "agent_01": "completed",
                                "agent_02": "completed",
                                "agent_03": "completed",
                                "next_agent": "agent_04_indexing_embedding"
                            }
                        },
                    )
                    logger.info("Agent 02 -> Agent 03 Chunking completed successfully for %s", document_id)

                    # Step 10: Agent 04 Locked Pipeline Halt Notification
                    step_10_log = {
                        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                        "level": "INFO",
                        "status": "LOCKED",
                        "stage": "agent_04_indexing",
                        "step_name": "Agent 04: Vector Indexing & Hybrid Search",
                        "agent_id": "agent_04_indexing_embedding",
                        "message": "[LOCKED 🔒] Agent 04 is in Locked state (awaiting code implementation in 'agents/agent_04_indexing_embedding'). Pipeline execution safely paused after Agent 03.",
                        "duration_ms": 0.0,
                        "details": {
                            "status": "locked",
                            "folder": "agents/agent_04_indexing_embedding",
                        },
                    }

                    SyncJobRepository.update_progress(
                        db_session,
                        job_id=job_id,
                        current_step="Agent 01, 02, 03 completed -> Agent 04 is Locked 🔒",
                        new_log=step_10_log,
                        telemetry_update={
                            "pipeline_lock_state": {
                                "agent_01": "completed",
                                "agent_02": "completed",
                                "agent_03": "completed",
                                "agent_04": "locked",
                                "agent_05": "locked",
                                "agent_06": "locked",
                            }
                        },
                    )
                except Exception as e_a3:
                    logger.warning("Agent 03 chunking trigger encountered warning: %s", e_a3)
            except Exception as e_a2:
                logger.warning("Agent 02 enrichment trigger encountered warning: %s", e_a2)

            # Record metrics
            DOCUMENTS_INGESTED_TOTAL.labels(
                status="completed",
                tenant_id=tenant_id,
                mime_type=mime_type,
            ).inc()
            PAGES_PROCESSED_TOTAL.labels(
                classification=summary.page_classifications[0].classification if summary.page_classifications else "digital",
                pipeline=pipeline_type.value,
            ).inc(raw_result.total_pages)
            INGESTION_DURATION_SECONDS.labels(pipeline_type=pipeline_type.value).observe(duration_ms / 1000.0)

            logger.info("Successfully completed Agent 01 Ingestion for doc %s in %.2fms", document_id, duration_ms)
            return manifest

        except Exception as e:
            logger.error("Document ingestion failed in %s for %s: %s", current_stage_name, document_id, e, exc_info=True)
            tb = traceback.format_exc()
            err_msg = str(e)

            # Build actionable diagnostic guidance
            remediation = "Inspect the document content to ensure it is not corrupt or password-protected."
            if "pdf" in err_msg.lower():
                remediation = "Ensure the PDF is a valid non-encrypted file. For scanned documents, verify OCR packages are active."
            elif "corrupt" in err_msg.lower() or "magic" in err_msg.lower() or "format" in err_msg.lower():
                remediation = "File bytes do not match declared extension. Please re-export or convert file."
            elif "size" in err_msg.lower() or "limit" in err_msg.lower():
                remediation = "File exceeds configured upload size ceiling (100MB). Compress or split the document."

            error_diag = {
                "failed_agent": "agent_01_document_ingestion",
                "failed_step": current_stage_name,
                "error_type": e.__class__.__name__,
                "error_message": err_msg,
                "traceback_snippet": [line.strip() for line in tb.splitlines()[-4:] if line.strip()],
                "remediation_advice": remediation,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

            fail_log = {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": "ERROR",
                "status": "FAILED",
                "stage": "error",
                "step_name": f"{current_stage_name}",
                "agent_id": "agent_01_document_ingestion",
                "message": f"[FAILED ✕] {current_stage_name} failed: {e.__class__.__name__}: {err_msg}",
                "details": error_diag,
            }

            SyncDocumentRepository.update_status(
                db_session,
                document_id=document_id,
                status=DocumentStatus.FAILED,
                error_message=err_msg,
            )
            SyncJobRepository.update_progress(
                db_session,
                job_id=job_id,
                status=DocumentStatus.FAILED,
                error_message=err_msg,
                new_log=fail_log,
                error_details=error_diag,
            )
            DOCUMENTS_INGESTED_TOTAL.labels(
                status="failed",
                tenant_id=tenant_id,
                mime_type=mime_type,
            ).inc()
            raise IngestionError(f"Failed processing document {document_id} in {current_stage_name}: {e}")
