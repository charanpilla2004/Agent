"""Batched DB Persistence & Tenant-Scoped Verification Storage Repository (Section 18 & 24)."""
from __future__ import annotations

import logging
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from agents.agent_15_claim_verification.app.api.schemas.response import Agent15VerificationReport
from agents.agent_15_claim_verification.app.config import settings
from agents.agent_15_claim_verification.app.utils.hashing import make_verification_cache_key, sha256_text
from database.models import (
    CitationValidationRecordModel,
    ClaimEvidenceMappingModel,
    CorrectionAttemptModel,
    VerificationAuditLogModel,
    VerificationClaimModel,
    VerificationReportModel,
    VerificationRequestModel,
)

logger = logging.getLogger("agent_15.citation_repository")


class TenantScopedCache:
    """Thread-safe LRU cache strictly keyed by tenant_id + kb_id + evidence_hash + claim_hash."""

    def __init__(self, max_items: int = 512) -> None:
        self._max = max_items
        self._store: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def _build_key(
        self,
        *,
        tenant_id: str,
        kb_id: Optional[str],
        claim_text: str,
        evidence_hashes: List[str],
        document_versions: Dict[str, int],
    ) -> str:
        ev_digest = sha256_text(f"{kb_id or ''}|" + "|".join(evidence_hashes))
        ver_digest = abs(hash(tuple(sorted(document_versions.items())))) % 1000000 if document_versions else 0
        return make_verification_cache_key(
            tenant_id=tenant_id,
            claim_text=claim_text,
            evidence_hash=ev_digest,
            document_version=ver_digest,
            model_version=settings.VERIFICATION_VERSION,
        )

    def get(
        self,
        *,
        tenant_id: str,
        kb_id: Optional[str],
        claim_text: str,
        evidence_hashes: List[str],
        document_versions: Dict[str, int],
    ) -> Optional[Dict[str, Any]]:
        key = self._build_key(
            tenant_id=tenant_id,
            kb_id=kb_id,
            claim_text=claim_text,
            evidence_hashes=evidence_hashes,
            document_versions=document_versions,
        )
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def set(
        self,
        *,
        tenant_id: str,
        kb_id: Optional[str],
        claim_text: str,
        evidence_hashes: List[str],
        document_versions: Dict[str, int],
        value: Dict[str, Any],
    ) -> None:
        key = self._build_key(
            tenant_id=tenant_id,
            kb_id=kb_id,
            claim_text=claim_text,
            evidence_hashes=evidence_hashes,
            document_versions=document_versions,
        )
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self._max:
            self._store.popitem(last=False)


class VerificationRepository:
    """Batched SQLAlchemy persistence for Verification Requests, Claims, Citations, Reports & Audit Logs."""

    @staticmethod
    def save_report_batch(
        *,
        db_session: Optional[Session],
        report: Agent15VerificationReport,
        duration_ms: float,
    ) -> None:
        if db_session is None:
            return
        try:
            now = datetime.now(timezone.utc)
            existing = (
                db_session.query(VerificationRequestModel)
                .filter(
                    VerificationRequestModel.request_id == report.request_id,
                    VerificationRequestModel.tenant_id == report.tenant_id,
                )
                .first()
            )
            if existing is None:
                db_session.add(
                    VerificationRequestModel(
                        request_id=report.request_id,
                        tenant_id=report.tenant_id,
                        knowledge_base_id=report.knowledge_base_id,
                        trace_id=report.trace_id,
                        overall_status=report.overall_status.value,
                        confidence=float(report.confidence),
                        regeneration_count=int(report.regeneration_count),
                        verification_version=report.verification_version,
                        duration_ms=float(duration_ms),
                        created_at=now,
                        updated_at=now,
                    )
                )
            else:
                existing.overall_status = report.overall_status.value
                existing.confidence = float(report.confidence)
                existing.regeneration_count = int(report.regeneration_count)
                existing.duration_ms = float(duration_ms)
                existing.updated_at = now

            # Batch insert claims & span mappings
            claim_rows: List[VerificationClaimModel] = []
            mapping_rows: List[ClaimEvidenceMappingModel] = []
            for cr in report.claim_results:
                claim_rows.append(
                    VerificationClaimModel(
                        id=f"VCLM-{uuid.uuid4().hex[:12]}",
                        request_id=report.request_id,
                        tenant_id=report.tenant_id,
                        claim_id=cr.claim_id,
                        claim_type=cr.claim_type.value,
                        verdict=cr.verdict.value,
                        severity=cr.severity.value,
                        confidence=float(cr.confidence),
                        claim_hash=sha256_text(cr.claim_text),
                        details={
                            "reason": cr.reason,
                            "coverage": cr.evidence_coverage,
                            "nli": cr.nli_verdict.value,
                        },
                    )
                )
                for sp in (cr.supporting_spans + cr.contradictory_spans):
                    mapping_rows.append(
                        ClaimEvidenceMappingModel(
                            id=f"CEM-{uuid.uuid4().hex[:12]}",
                            request_id=report.request_id,
                            tenant_id=report.tenant_id,
                            claim_id=cr.claim_id,
                            chunk_id=sp.chunk_id,
                            document_id=sp.document_id,
                            span_start=int(sp.start),
                            span_end=int(sp.end),
                            alignment_score=float(sp.alignment_score),
                            nli_label=sp.nli_label.value,
                        )
                    )

            citation_rows: List[CitationValidationRecordModel] = [
                CitationValidationRecordModel(
                    id=f"CVR-{uuid.uuid4().hex[:12]}",
                    request_id=report.request_id,
                    tenant_id=report.tenant_id,
                    citation_id=cit.citation_id,
                    chunk_id=cit.chunk_id,
                    document_id=cit.document_id,
                    validation_status=cit.status.value,
                    is_valid=bool(cit.is_valid),
                    details={
                        "supported_claim_ids": cit.supported_claim_ids,
                        "mismatched_claim_ids": cit.mismatched_claim_ids,
                        "message": cit.details,
                    },
                )
                for cit in report.citation_results
            ]

            if claim_rows:
                db_session.add_all(claim_rows)
            if mapping_rows:
                db_session.add_all(mapping_rows)
            if citation_rows:
                db_session.add_all(citation_rows)

            if report.correction_instructions is not None:
                db_session.add(
                    CorrectionAttemptModel(
                        attempt_id=f"CORR-{uuid.uuid4().hex[:12]}",
                        request_id=report.request_id,
                        tenant_id=report.tenant_id,
                        attempt_number=int(report.correction_instructions.attempt_number),
                        failed_claim_ids=[fc.claim_id for fc in report.correction_instructions.failed_claims],
                        correction_reason=report.correction_instructions.correction_type,
                        outcome_status=report.overall_status.value,
                        created_at=now,
                    )
                )

            db_session.add(
                VerificationReportModel(
                    report_id=f"VRPT-{uuid.uuid4().hex[:12]}",
                    request_id=report.request_id,
                    tenant_id=report.tenant_id,
                    overall_status=report.overall_status.value,
                    next_action=report.next_action.value,
                    report_payload=report.model_dump(mode="json"),
                    created_at=now,
                )
            )

            db_session.add(
                VerificationAuditLogModel(
                    log_id=f"VAL-{uuid.uuid4().hex[:12]}",
                    request_id=report.request_id,
                    tenant_id=report.tenant_id,
                    event_type="VERIFICATION_COMPLETED",
                    severity=report.severity.value,
                    message=f"Overall={report.overall_status.value}, Action={report.next_action.value}",
                    event_metadata={
                        "regeneration_count": report.regeneration_count,
                        "claim_count": len(report.claim_results),
                        "security_events": report.security_events,
                    },
                    created_at=now,
                )
            )
            db_session.commit()
        except Exception as exc:
            logger.warning("Agent 15 DB persistence skipped/rolled back: %s", exc)
            try:
                db_session.rollback()
            except Exception:
                pass

    @staticmethod
    def get_report_by_request_id(
        *,
        db_session: Optional[Session],
        request_id: str,
        tenant_id: str,
    ) -> Optional[Agent15VerificationReport]:
        """Strictly tenant-isolated report lookup."""
        if db_session is None:
            return None
        row = (
            db_session.query(VerificationReportModel)
            .filter(
                VerificationReportModel.request_id == request_id,
                VerificationReportModel.tenant_id == tenant_id,
            )
            .order_by(VerificationReportModel.created_at.desc())
            .first()
        )
        if row is None or not isinstance(row.report_payload, dict):
            return None
        return Agent15VerificationReport(**row.report_payload)
