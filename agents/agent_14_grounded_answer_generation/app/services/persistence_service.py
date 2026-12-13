"""Tenant-Scoped SQLAlchemy Persistence Service for Agent 14 Generation Metadata & Audit Trails."""
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from database.models import (
    GeneratedCitationModel,
    GeneratedClaimModel,
    GenerationAttemptModel,
    GenerationOutputModel,
    GenerationRequestModel,
    GenerationValidationResultModel,
    PromptVersionModel,
)
from agents.agent_14_grounded_answer_generation.app.core.generation_engine import AttemptTelemetry
from agents.agent_14_grounded_answer_generation.app.models.response_models import Agent14GenerateResponse


class GenerationPersistenceService:
    """Persists request metadata, attempts, prompt hashes, claims, citations & validation outcomes."""

    @staticmethod
    def save_generation(
        *,
        response: Agent14GenerateResponse,
        strategy: str,
        template_id: str,
        attempts: List[AttemptTelemetry],
        conversation_id: Optional[str] = None,
        db_session: Optional[Session] = None,
    ) -> None:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            # 1. Immutable Prompt Version registration
            if response.prompt_hash:
                pv = (
                    db.query(PromptVersionModel)
                    .filter(PromptVersionModel.prompt_hash == response.prompt_hash)
                    .first()
                )
                if pv is None:
                    db.add(
                        PromptVersionModel(
                            prompt_hash=response.prompt_hash,
                            template_id=template_id,
                            prompt_version=response.prompt_version,
                            task_profile=strategy,
                        )
                    )

            # 2. Request record (idempotent upsert by request_id)
            req_row = (
                db.query(GenerationRequestModel)
                .filter(
                    GenerationRequestModel.tenant_id == response.tenant_id,
                    GenerationRequestModel.request_id == response.request_id,
                )
                .first()
            )
            tot_ms = float((response.generation_metadata or {}).get("latency_ms", 0.0) or 0.0)
            if req_row is None:
                req_row = GenerationRequestModel(
                    request_id=response.request_id,
                    tenant_id=response.tenant_id,
                    user_id=response.user_id,
                    conversation_id=conversation_id,
                    context_package_id=response.context_package_id,
                    trace_id=response.trace_id,
                    strategy=strategy,
                    generation_status=response.status.value,
                    prompt_version=response.prompt_version,
                    prompt_hash=response.prompt_hash,
                    agent_version=response.agent_version,
                    schema_version=response.schema_version,
                    total_latency_ms=tot_ms,
                )
                db.add(req_row)
            else:
                req_row.generation_status = response.status.value
                req_row.total_latency_ms = tot_ms

            db.flush()

            # 3. Attempts
            for att in attempts:
                db.add(
                    GenerationAttemptModel(
                        attempt_id=att.attempt_id,
                        request_id=response.request_id,
                        tenant_id=response.tenant_id,
                        attempt_number=att.attempt_number,
                        provider=att.provider,
                        model=att.model,
                        temperature=att.temperature,
                        max_output_tokens=att.max_output_tokens,
                        input_tokens=att.input_tokens,
                        output_tokens=att.output_tokens,
                        latency_ms=att.latency_ms,
                        status=att.status,
                        error_code=att.error_code,
                    )
                )

            # 4. Output summary (avoid storing duplicate raw evidence; reference context_package_id)
            v = response.validation_results
            db.add(
                GenerationOutputModel(
                    output_id=f"OUT-{uuid.uuid4().hex[:12].upper()}",
                    request_id=response.request_id,
                    tenant_id=response.tenant_id,
                    status=response.status.value,
                    answer_summary=(response.answer or "")[:1000],
                    limitations=list(response.limitations),
                    citation_coverage=v.citation_coverage_ratio,
                    grounding_score=v.grounding_score,
                )
            )

            # 5. Claims
            for cl in response.claims:
                db.add(
                    GeneratedClaimModel(
                        id=f"GCLM-{uuid.uuid4().hex[:12].upper()}",
                        request_id=response.request_id,
                        tenant_id=response.tenant_id,
                        claim_id=cl.claim_id,
                        claim_text=cl.text[:1000],
                        grounding_status=cl.grounding_status.value,
                        entailment_score=cl.entailment_score,
                        numerical_valid=(cl.grounding_status.value != "NUMERICAL_MISMATCH"),
                        cited_chunk_ids=list(cl.citations),
                    )
                )

            # 6. Citations
            for cit in response.citations:
                db.add(
                    GeneratedCitationModel(
                        id=f"GCIT-{uuid.uuid4().hex[:12].upper()}",
                        request_id=response.request_id,
                        tenant_id=response.tenant_id,
                        chunk_id=cit.chunk_id,
                        document_id=cit.document_id,
                        page_number=cit.page,
                        section_path=cit.section,
                        document_version=cit.document_version,
                        is_valid=cit.is_valid,
                    )
                )

            # 7. Validation Result Scorecard
            db.add(
                GenerationValidationResultModel(
                    id=f"GVAL-{uuid.uuid4().hex[:12].upper()}",
                    request_id=response.request_id,
                    tenant_id=response.tenant_id,
                    grounding_passed=v.grounding_passed,
                    citations_passed=v.citations_passed,
                    numerical_passed=v.numerical_passed,
                    temporal_passed=v.temporal_passed,
                    consistency_passed=v.consistency_passed,
                    safety_passed=v.safety_passed,
                    details={
                        "grounding_score": v.grounding_score,
                        "citation_coverage_ratio": v.citation_coverage_ratio,
                        "evidence_coverage_score": v.evidence_coverage_score,
                    },
                )
            )

            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            if own:
                db.close()

    @staticmethod
    def get_request_record(
        *,
        tenant_id: str,
        request_id: str,
        db_session: Optional[Session] = None,
    ) -> Optional[Dict[str, Any]]:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            row = (
                db.query(GenerationRequestModel)
                .filter(
                    GenerationRequestModel.tenant_id == tenant_id,
                    GenerationRequestModel.request_id == request_id,
                )
                .first()
            )
            if row is None:
                return None
            atts = (
                db.query(GenerationAttemptModel)
                .filter(
                    GenerationAttemptModel.tenant_id == tenant_id,
                    GenerationAttemptModel.request_id == request_id,
                )
                .all()
            )
            vals = (
                db.query(GenerationValidationResultModel)
                .filter(
                    GenerationValidationResultModel.tenant_id == tenant_id,
                    GenerationValidationResultModel.request_id == request_id,
                )
                .first()
            )
            return {
                "request_id": row.request_id,
                "tenant_id": row.tenant_id,
                "context_package_id": row.context_package_id,
                "strategy": row.strategy,
                "generation_status": row.generation_status,
                "prompt_version": row.prompt_version,
                "prompt_hash": row.prompt_hash,
                "total_latency_ms": row.total_latency_ms,
                "attempts": [
                    {
                        "attempt_number": a.attempt_number,
                        "provider": a.provider,
                        "model": a.model,
                        "status": a.status,
                        "latency_ms": a.latency_ms,
                    }
                    for a in atts
                ],
                "validation": vals.details if vals else {},
            }
        finally:
            if own:
                db.close()
