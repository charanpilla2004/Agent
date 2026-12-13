"""Idempotent Repository Persisting Agent 13 Context Package Metadata & Conflicts (SQLite/PostgreSQL)."""
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from database.models import Agent13ContextRecordModel
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import Agent13ContextPackage


class ContextRepository:
    """Persists context package metadata, provenance chunk IDs & conflicts strictly scoped by tenant_id."""

    @staticmethod
    def save_context(
        *,
        package: Agent13ContextPackage,
        generation_model: str,
        db_session: Optional[Session] = None,
    ) -> Agent13ContextRecordModel:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            existing = (
                db.query(Agent13ContextRecordModel)
                .filter(
                    Agent13ContextRecordModel.tenant_id == package.tenant_id,
                    Agent13ContextRecordModel.request_id == package.request_id,
                )
                .first()
            )
            stats = package.context_statistics
            prov_ids = [e.chunk_id for e in package.evidence]
            conf_meta = [
                {
                    "conflict_id": c.conflict_id,
                    "topic_key": c.topic_key,
                    "document_ids": c.document_ids,
                    "resolution_status": c.resolution_status,
                }
                for c in package.conflicts
            ]
            snapshot = {
                "context_id": package.context_id,
                "request_id": package.request_id,
                "tenant_id": package.tenant_id,
                "status": package.status.value,
                "evidence_chunk_ids": prov_ids,
                "propositions_count": stats.propositions_count,
                "raptor_summaries_count": stats.raptor_summaries_count,
                "total_tokens": stats.total_tokens,
                "token_budget": stats.token_budget,
            }

            if existing is not None:
                existing.generation_model = generation_model
                existing.status = package.status.value
                existing.input_evidence_count = stats.input_evidence_count
                existing.expanded_evidence_count = stats.expanded_evidence_count
                existing.deduplicated_count = stats.deduplicated_count
                existing.final_evidence_count = stats.final_evidence_count
                existing.compressed_count = stats.compressed_count
                existing.total_tokens = stats.total_tokens
                existing.token_budget = stats.token_budget
                existing.evidence_provenance_ids = prov_ids
                existing.conflicts_metadata = conf_meta
                existing.question_coverage = package.question_coverage
                existing.validation_summary = package.validation.model_dump()
                existing.warnings = list(package.warnings)
                existing.package_snapshot = snapshot
                existing.duration_ms = stats.latency_ms
                record = existing
            else:
                record = Agent13ContextRecordModel(
                    context_id=package.context_id,
                    request_id=package.request_id,
                    tenant_id=package.tenant_id,
                    user_id=package.user_id,
                    trace_id=package.trace_id,
                    generation_model=generation_model,
                    status=package.status.value,
                    input_evidence_count=stats.input_evidence_count,
                    expanded_evidence_count=stats.expanded_evidence_count,
                    deduplicated_count=stats.deduplicated_count,
                    final_evidence_count=stats.final_evidence_count,
                    compressed_count=stats.compressed_count,
                    total_tokens=stats.total_tokens,
                    token_budget=stats.token_budget,
                    evidence_provenance_ids=prov_ids,
                    conflicts_metadata=conf_meta,
                    question_coverage=package.question_coverage,
                    validation_summary=package.validation.model_dump(),
                    warnings=list(package.warnings),
                    package_snapshot=snapshot,
                    duration_ms=stats.latency_ms,
                )
                db.add(record)

            db.commit()
            db.refresh(record)
            return record
        except Exception:
            db.rollback()
            raise
        finally:
            if own:
                db.close()

    @staticmethod
    def get_by_context_id(
        *,
        tenant_id: str,
        context_id: str,
        db_session: Optional[Session] = None,
    ) -> Optional[Agent13ContextRecordModel]:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            return (
                db.query(Agent13ContextRecordModel)
                .filter(
                    Agent13ContextRecordModel.tenant_id == tenant_id,
                    Agent13ContextRecordModel.context_id == context_id,
                )
                .first()
            )
        finally:
            if own:
                db.close()

    @staticmethod
    def get_by_request_id(
        *,
        tenant_id: str,
        request_id: str,
        db_session: Optional[Session] = None,
    ) -> Optional[Agent13ContextRecordModel]:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            return (
                db.query(Agent13ContextRecordModel)
                .filter(
                    Agent13ContextRecordModel.tenant_id == tenant_id,
                    Agent13ContextRecordModel.request_id == request_id,
                )
                .first()
            )
        finally:
            if own:
                db.close()
