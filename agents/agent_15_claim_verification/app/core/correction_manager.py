"""Targeted Regeneration & Correction Payload Manager (Agent 15 -> Agent 14)."""
from __future__ import annotations

from typing import Dict, List

from agents.agent_15_claim_verification.app.api.schemas.claim import (
    CitationValidationResultItem,
    ClaimVerificationResult,
    CorrectionRequestPayload,
    FailedClaimCorrectionItem,
)
from agents.agent_15_claim_verification.app.api.schemas.request import EvidenceChunkInput
from agents.agent_15_claim_verification.app.models.enums import (
    CitationValidationStatus,
    ClaimVerdict,
)


class CorrectionManager:
    """Builds targeted, claim-level correction payloads for bounded Agent 14 regeneration."""

    @staticmethod
    def build_correction_request(
        *,
        request_id: str,
        claim_results: List[ClaimVerificationResult],
        citation_results: List[CitationValidationResultItem],
        evidence_by_chunk: Dict[str, EvidenceChunkInput],
        attempt_number: int,
    ) -> CorrectionRequestPayload:
        failed_items: List[FailedClaimCorrectionItem] = []

        invalid_cit_map = {
            c.citation_id: c
            for c in citation_results
            if not c.is_valid
            and c.status
            in {
                CitationValidationStatus.INVALID_CITATION,
                CitationValidationStatus.BROKEN_REFERENCE,
                CitationValidationStatus.IRRELEVANT_CITATION,
                CitationValidationStatus.CONTRADICTORY_CITATION,
                CitationValidationStatus.VERSION_MISMATCH,
                CitationValidationStatus.REVOKED_SOURCE,
                CitationValidationStatus.OUTDATED_SOURCE,
            }
        }

        for cr in claim_results:
            needs_fix = cr.verdict in {
                ClaimVerdict.CONTRADICTED,
                ClaimVerdict.UNSUPPORTED,
                ClaimVerdict.INSUFFICIENT_EVIDENCE,
                ClaimVerdict.NEEDS_REVIEW,
            } or bool(cr.omitted_exceptions) or (
                cr.verdict == ClaimVerdict.PARTIALLY_SUPPORTED
                and bool(cr.numerical_check and not cr.numerical_check.passed)
            )
            bad_cits = [cid for cid in cr.attached_citations if cid in invalid_cit_map]
            if not needs_fix and not bad_cits:
                continue

            # Gather supporting evidence snippets from supporting_spans or contradictory_spans
            supporting_cids: List[str] = []
            snippets: List[str] = []
            for sp in (cr.contradictory_spans + cr.supporting_spans)[:3]:
                if sp.chunk_id not in supporting_cids:
                    supporting_cids.append(sp.chunk_id)
                if sp.excerpt:
                    snippets.append(f"[{sp.chunk_id}] {sp.excerpt}")
                elif sp.chunk_id in evidence_by_chunk:
                    snippets.append(f"[{sp.chunk_id}] {evidence_by_chunk[sp.chunk_id].text[:240]}")

            if not snippets and evidence_by_chunk:
                first_chunk = next(iter(evidence_by_chunk.values()))
                supporting_cids.append(first_chunk.chunk_id)
                snippets.append(f"[{first_chunk.chunk_id}] {first_chunk.text[:240]}")

            # Determine explicit corrective action
            if cr.verdict == ClaimVerdict.CONTRADICTED:
                required_action = "REPLACE_CLAIM_FROM_EVIDENCE"
            elif cr.omitted_exceptions:
                conds = "; ".join(ex.condition_text for ex in cr.omitted_exceptions[:2])
                required_action = f"ADD_OMITTED_CONDITIONS: {conds}"
            elif bad_cits:
                required_action = f"FIX_OR_REPLACE_CITATIONS: {', '.join(bad_cits)}"
            elif cr.verdict in {ClaimVerdict.UNSUPPORTED, ClaimVerdict.INSUFFICIENT_EVIDENCE}:
                required_action = "REMOVE_OR_QUALIFY_UNSUPPORTED_CLAIM"
            else:
                required_action = "REVISE_CLAIM_WITH_EXACT_EVIDENCE"

            problem_parts: List[str] = []
            if cr.reason:
                problem_parts.append(cr.reason)
            if bad_cits:
                problem_parts.append(
                    "Invalid citations: "
                    + ", ".join(f"{cid} ({invalid_cit_map[cid].status.value})" for cid in bad_cits)
                )

            failed_items.append(
                FailedClaimCorrectionItem(
                    claim_id=cr.claim_id,
                    original_claim=cr.claim_text,
                    problem=" | ".join(problem_parts) or cr.verdict.value,
                    correct_evidence=" || ".join(snippets) if snippets else "No matching evidence found.",
                    supporting_chunk_ids=supporting_cids,
                    required_action=required_action,
                )
            )

        corr_type = "CLAIM_CORRECTION"
        if any(cr.verdict == ClaimVerdict.CONTRADICTED for cr in claim_results):
            corr_type = "FACTUAL_CONTRADICTION_CORRECTION"
        elif any(cr.omitted_exceptions for cr in claim_results):
            corr_type = "EXCEPTION_COMPLETENESS_CORRECTION"

        return CorrectionRequestPayload(
            request_id=request_id,
            target_agent="AGENT_14",
            correction_type=corr_type,
            failed_claims=failed_items,
            preserve_supported_claims=True,
            attempt_number=attempt_number,
        )
