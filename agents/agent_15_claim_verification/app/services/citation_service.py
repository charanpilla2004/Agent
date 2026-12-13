"""Citation Validation Orchestration Service."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from agents.agent_15_claim_verification.app.api.schemas.claim import (
    CitationValidationResultItem,
    ExtractedClaim,
)
from agents.agent_15_claim_verification.app.api.schemas.request import (
    CitationRefInput,
    EvidenceChunkInput,
)
from agents.agent_15_claim_verification.app.core.citation_mapper import CitationMapper
from agents.agent_15_claim_verification.app.core.citation_validator import CitationValidator
from agents.agent_15_claim_verification.app.models.enums import CitationValidationStatus


class CitationService:
    """Coordinates citation tag discovery, claim linkage & batched provenance validation."""

    @staticmethod
    def validate_citations(
        *,
        tenant_id: str,
        authorized_kb_ids: List[str],
        generated_answer: str,
        claims: List[ExtractedClaim],
        citation_refs: List[CitationRefInput],
        evidence_by_chunk: Dict[str, EvidenceChunkInput],
        document_metadata_map: Optional[Dict[str, Dict[str, Any]]] = None,
        db_session: Optional[Session] = None,
    ) -> Tuple[List[CitationValidationResultItem], Dict[str, CitationValidationStatus], Dict[str, List[str]]]:
        answer_tags = CitationMapper.extract_tags_from_text(generated_answer)
        all_tags: List[str] = list(dict.fromkeys(answer_tags + [t for c in claims for t in c.attached_citations]))

        results, status_by_tag = CitationValidator.validate_batch(
            tenant_id=tenant_id,
            authorized_kb_ids=authorized_kb_ids,
            citation_refs=citation_refs,
            all_attached_tags=all_tags,
            evidence_by_chunk=evidence_by_chunk,
            document_metadata_map=document_metadata_map,
            db_session=db_session,
        )

        known_chunks = set(evidence_by_chunk.keys())
        claim_targets: Dict[str, List[str]] = {}
        for c in claims:
            claim_targets[c.claim_id] = CitationMapper.resolve_claim_chunk_targets(
                claim=c,
                citation_refs=citation_refs,
                known_chunk_ids=known_chunks,
            )

        return results, status_by_tag, claim_targets
