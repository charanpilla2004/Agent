"""Task 5: Calibrated Verdict Aggregator Distinguishing UNSUPPORTED vs CONTRADICTED vs PARTIAL."""
from typing import List, Optional, Tuple

from agents.agent_15_claim_verification.app.api.schemas.claim import (
    DateVerificationDetail,
    EntityVerificationDetail,
    NumericalVerificationDetail,
    OmittedExceptionDetail,
)
from agents.agent_15_claim_verification.app.config import settings
from agents.agent_15_claim_verification.app.models.enums import (
    CitationValidationStatus,
    ClaimVerdict,
    NliLabel,
    SeverityLevel,
)
from agents.agent_15_claim_verification.app.models.verification import NliResult


class UnsupportedClaimDetector:
    """Combines deterministic checks + NLI signals without conflating lack of support with contradiction."""

    @staticmethod
    def decide_claim_verdict(
        *,
        nli_res: NliResult,
        evidence_coverage: float,
        numerical: NumericalVerificationDetail,
        date_check: DateVerificationDetail,
        entity_check: EntityVerificationDetail,
        omitted_exceptions: List[OmittedExceptionDetail],
        citation_statuses: List[CitationValidationStatus],
        require_citations: bool,
        has_evidence: bool,
    ) -> Tuple[ClaimVerdict, SeverityLevel, float, str]:
        if not has_evidence:
            return (
                ClaimVerdict.INSUFFICIENT_EVIDENCE,
                SeverityLevel.HIGH,
                0.0,
                "No authorized evidence chunks match this claim.",
            )

        # Explicit contradictions first (numeric mismatch, date mismatch, entity relation reversal, NLI contradiction)
        if not numerical.passed:
            return ClaimVerdict.CONTRADICTED, SeverityLevel.CRITICAL, 0.92, numerical.reason
        if not date_check.passed:
            sev = SeverityLevel.HIGH if date_check.ambiguous_dates else SeverityLevel.CRITICAL
            return (
                ClaimVerdict.NEEDS_REVIEW if date_check.ambiguous_dates else ClaimVerdict.CONTRADICTED,
                sev,
                0.85,
                date_check.reason,
            )
        if entity_check.relationship_mismatch:
            return ClaimVerdict.CONTRADICTED, SeverityLevel.CRITICAL, 0.90, entity_check.reason
        if nli_res.label == NliLabel.CONTRADICTION:
            return ClaimVerdict.CONTRADICTED, SeverityLevel.CRITICAL, nli_res.contradiction_prob, nli_res.reason
        if not entity_check.passed:
            return ClaimVerdict.UNSUPPORTED, SeverityLevel.HIGH, 0.25, entity_check.reason

        # Security / invalid citation failures
        bad_cit_statuses = {
            CitationValidationStatus.INVALID_CITATION,
            CitationValidationStatus.BROKEN_REFERENCE,
            CitationValidationStatus.TENANT_MISMATCH,
            CitationValidationStatus.REVOKED_SOURCE,
            CitationValidationStatus.VERSION_MISMATCH,
            CitationValidationStatus.OUTDATED_SOURCE,
            CitationValidationStatus.SOURCE_UNAVAILABLE,
        }
        if any(st in bad_cit_statuses for st in citation_statuses):
            return (
                ClaimVerdict.UNSUPPORTED,
                SeverityLevel.HIGH,
                0.20,
                f"Attached citation validation failed: {[s.value for s in citation_statuses if s in bad_cit_statuses]}.",
            )
        if require_citations and not citation_statuses:
            return ClaimVerdict.UNSUPPORTED, SeverityLevel.MEDIUM, 0.35, "Required citation is missing for factual claim."

        # Missing material exception/condition turns an otherwise matching claim into PARTIALLY_SUPPORTED
        if omitted_exceptions:
            top_sev = omitted_exceptions[0].severity
            return (
                ClaimVerdict.PARTIALLY_SUPPORTED,
                top_sev,
                round(max(0.40, nli_res.entailment_prob * 0.75), 4),
                f"Material evidence condition/exception omitted: {omitted_exceptions[0].condition_text}",
            )

        if nli_res.label == NliLabel.ENTAILMENT:
            return ClaimVerdict.SUPPORTED, SeverityLevel.LOW, nli_res.entailment_prob, nli_res.reason

        if evidence_coverage >= settings.PARTIAL_SUPPORT_THRESHOLD:
            return (
                ClaimVerdict.PARTIALLY_SUPPORTED,
                SeverityLevel.MEDIUM,
                round(evidence_coverage, 4),
                "Evidence partially supports the claim but does not entail every element.",
            )

        return (
            ClaimVerdict.UNSUPPORTED,
            SeverityLevel.HIGH,
            round(nli_res.entailment_prob, 4),
            nli_res.reason or "Supplied evidence does not establish the claim.",
        )
