"""Strict Citation Existence, Tenant & Entailment Validator (Zero Citation Fabrication)."""
from typing import Dict, List, Tuple

from agents.agent_14_grounded_answer_generation.app.citations.citation_extractor import CitationExtractor
from agents.agent_14_grounded_answer_generation.app.models.citation_models import (
    CitationCoverageSummary,
    ValidatedCitation,
)
from agents.agent_14_grounded_answer_generation.app.models.claim_models import (
    ClaimGroundingStatus,
    GeneratedClaim,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import ContextEvidenceItemInput


class CitationValidator:
    """Validates that every citation resolves to an approved Agent 13 chunk and supports its attached claim."""

    @staticmethod
    def validate_and_resolve(
        *,
        claims: List[GeneratedClaim],
        answer_text: str,
        evidence_list: List[ContextEvidenceItemInput],
    ) -> Tuple[List[ValidatedCitation], CitationCoverageSummary]:
        ev_by_id: Dict[str, ContextEvidenceItemInput] = {e.chunk_id: e for e in evidence_list}
        claim_by_id: Dict[str, GeneratedClaim] = {c.claim_id: c for c in claims}
        all_refs = CitationExtractor.extract_all(claims=claims, answer_text=answer_text)
        cid_to_claims = CitationExtractor.claim_citation_map(claims)

        invalid_refs: List[str] = []
        unentailed_pairs: List[str] = []
        resolved: List[ValidatedCitation] = []

        for cid in all_refs:
            ev = ev_by_id.get(cid)
            if ev is None:
                invalid_refs.append(cid)
                continue

            linked_claims = cid_to_claims.get(cid, [])
            entailed_ids: List[str] = []
            for cl_id in linked_claims:
                cl = claim_by_id.get(cl_id)
                if cl and cl.grounding_status == ClaimGroundingStatus.SUPPORTED and cid in cl.matched_evidence_ids:
                    entailed_ids.append(cl_id)
                elif cl:
                    unentailed_pairs.append(f"{cl_id}->{cid}")

            complete = bool(ev.document_name and ev.page is not None and ev.document_version is not None)
            note = "" if complete else "Incomplete source metadata preserved truthfully (no values fabricated)."
            if not entailed_ids and linked_claims:
                note = f"Citation resolved in context but did not entail claim(s): {linked_claims}"

            resolved.append(
                ValidatedCitation(
                    chunk_id=ev.chunk_id,
                    document_id=ev.document_id,
                    document_name=ev.document_name,
                    page=ev.page,
                    section=ev.section,
                    document_version=ev.document_version,
                    effective_date=ev.effective_date,
                    source=ev.source,
                    entailed_claims=entailed_ids,
                    is_valid=bool(not linked_claims or entailed_ids),
                    citation_complete=complete,
                    validation_note=note,
                )
            )

        sup_claims = [c for c in claims if c.grounding_status == ClaimGroundingStatus.SUPPORTED]
        cited_sup = [c for c in sup_claims if any(r in ev_by_id for r in c.citations)]
        cov_ratio = round(len(cited_sup) / max(1, len(sup_claims)), 4) if sup_claims else 0.0

        summary = CitationCoverageSummary(
            total_factual_claims=len(claims),
            cited_supported_claims=len(cited_sup),
            invalid_citation_refs=invalid_refs,
            unentailed_citation_pairs=unentailed_pairs,
            coverage_ratio=cov_ratio,
        )
        return resolved, summary
