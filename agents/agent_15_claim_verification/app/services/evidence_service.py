"""Evidence Intake, Tenant/KB Security Filtering & Provenance Metadata Service."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set
from sqlalchemy.orm import Session

from agents.agent_15_claim_verification.app.api.schemas.request import EvidenceChunkInput
from agents.agent_15_claim_verification.app.repositories.document_repository import DocumentRepository
from agents.agent_15_claim_verification.app.security.access_validator import AccessValidator
from agents.agent_15_claim_verification.app.utils.text_utils import sanitize_untrusted_text


@dataclass
class PreparedEvidenceContext:
    evidence_by_chunk: Dict[str, EvidenceChunkInput]
    document_metadata_map: Dict[str, Dict[str, Any]]
    document_versions: Dict[str, int]
    evidence_hashes: List[str]
    security_events: List[str]
    rejected_chunk_ids: List[str]


class EvidenceService:
    """Validates tenant ownership, KB scope, active status & sanitizes untrusted chunk text."""

    @staticmethod
    def prepare_evidence(
        *,
        tenant_id: str,
        authorized_kb_ids: List[str],
        user_roles: Optional[List[str]] = None,
        evidence: List[EvidenceChunkInput],
        request_doc_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
        db_session: Optional[Session] = None,
    ) -> PreparedEvidenceContext:
        outcome = AccessValidator.filter_and_audit(
            tenant_id=tenant_id,
            authorized_kb_ids=authorized_kb_ids,
            user_roles=user_roles or [],
            evidence=evidence,
            db_session=db_session,
        )

        sec_events: List[str] = []
        if outcome.cross_tenant_chunk_ids:
            sec_events.append(f"CROSS_TENANT_EVIDENCE_REJECTED:{','.join(outcome.cross_tenant_chunk_ids)}")
        if outcome.unauthorized_kb_chunk_ids:
            sec_events.append(f"UNAUTHORIZED_KB_EVIDENCE_REJECTED:{','.join(outcome.unauthorized_kb_chunk_ids)}")
        if outcome.revoked_or_deleted_ids:
            sec_events.append(f"REVOKED_SOURCE_REJECTED:{','.join(outcome.revoked_or_deleted_ids)}")
        if outcome.acl_denied_ids:
            sec_events.append(f"ACL_DENIED_EVIDENCE_REJECTED:{','.join(outcome.acl_denied_ids)}")

        valid_chunks = outcome.authorized

        # Merge request-supplied metadata with batched DB lookup (never N+1 per claim)
        merged_doc_meta: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in (request_doc_metadata or {}).items()
        }
        doc_ids: Set[str] = {ch.document_id for ch in valid_chunks}
        db_doc_meta = DocumentRepository.fetch_document_metadata_batch(
            db_session=db_session,
            tenant_id=tenant_id,
            document_ids=doc_ids,
        )
        for doc_id, meta in db_doc_meta.items():
            existing = merged_doc_meta.setdefault(doc_id, {})
            existing.update(meta)

        sanitized_by_chunk: Dict[str, EvidenceChunkInput] = {}
        valid_chunk_ids = {c.chunk_id for c in valid_chunks}
        rejected_chunk_ids: List[str] = [c.chunk_id for c in evidence if c.chunk_id not in valid_chunk_ids]
        doc_versions: Dict[str, int] = {}
        hashes: List[str] = []

        for ch in valid_chunks:
            safe_text = sanitize_untrusted_text(ch.text)
            sanitized_ch = ch.model_copy(update={"text": safe_text})
            sanitized_by_chunk[ch.chunk_id] = sanitized_ch
            if ch.document_version is not None:
                doc_versions[ch.document_id] = int(ch.document_version)
            if ch.content_hash:
                hashes.append(ch.content_hash)

        return PreparedEvidenceContext(
            evidence_by_chunk=sanitized_by_chunk,
            document_metadata_map=merged_doc_meta,
            document_versions=doc_versions,
            evidence_hashes=sorted(set(hashes)),
            security_events=sec_events,
            rejected_chunk_ids=rejected_chunk_ids,
        )
