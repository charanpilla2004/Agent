"""Non-Averaging Verification Decision Engine & Critical-Claim Hard Gates (Section 14)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from agents.agent_15_claim_verification.app.api.schemas.claim import (
    CitationValidationResultItem,
    ClaimVerificationResult,
    ConflictPreservationItem,
    OmittedExceptionDetail,
)
from agents.agent_15_claim_verification.app.models.enums import (
    CitationValidationStatus,
    ClaimVerdict,
    OverallVerificationStatus,
    SeverityLevel,
    VerificationNextAction,
)


@dataclass(frozen=True)
class DecisionOutcome:
    overall_status: OverallVerificationStatus
    next_action: VerificationNextAction
    confidence: float
    severity: SeverityLevel
    warnings: List[str]
    needs_correction: bool
    needs_more_retrieval: bool


class VerificationDecisionEngine:
    """Computes final verification state without hiding critical failures via score averaging."""

    @staticmethod
    def decide(
        *,
        claim_results: List[ClaimVerificationResult],
        citation_results: List[CitationValidationResultItem],
        conflicts: List[ConflictPreservationItem],
        exceptions: List[OmittedExceptionDetail],
        security_events: List[str],
        has_evidence: bool,
        regeneration_count: int,
        max_regeneration_attempts: int,
        strict_mode: bool,
        require_citations: bool,
        generated_answer: str,
    ) -> DecisionOutcome:
        warnings: List[str] = []

        # 1. Fail-closed security hard gate
        if security_events or any(
            c.status in {CitationValidationStatus.TENANT_MISMATCH, CitationValidationStatus.REVOKED_SOURCE}
            for c in citation_results
        ):
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.BLOCKED,
                next_action=VerificationNextAction.BLOCK_RESPONSE,
                confidence=0.0,
                severity=SeverityLevel.CRITICAL,
                warnings=["Security or revoked-source policy gate triggered."],
                needs_correction=False,
                needs_more_retrieval=False,
            )

        # 2. Empty answer or zero evidence check
        ans_lower = (generated_answer or "").strip().lower()
        explicit_abstention = any(
            phrase in ans_lower
            for phrase in (
                "insufficient evidence",
                "do not have sufficient",
                "not enough information",
                "cannot verify",
                "no evidence found",
                "does not specify",
                "cannot answer",
            )
        )

        if not has_evidence:
            if explicit_abstention or not claim_results:
                return DecisionOutcome(
                    overall_status=OverallVerificationStatus.INSUFFICIENT_EVIDENCE,
                    next_action=VerificationNextAction.ABSTAIN,
                    confidence=0.25,
                    severity=SeverityLevel.HIGH,
                    warnings=["No approved evidence available for verification."],
                    needs_correction=False,
                    needs_more_retrieval=True,
                )
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.INSUFFICIENT_EVIDENCE,
                next_action=VerificationNextAction.REQUEST_ADDITIONAL_RETRIEVAL,
                confidence=0.0,
                severity=SeverityLevel.CRITICAL,
                warnings=["Claims made without any approved evidence chunks."],
                needs_correction=False,
                needs_more_retrieval=True,
            )

        if not claim_results:
            if explicit_abstention:
                return DecisionOutcome(
                    overall_status=OverallVerificationStatus.INSUFFICIENT_EVIDENCE,
                    next_action=VerificationNextAction.ABSTAIN,
                    confidence=0.6,
                    severity=SeverityLevel.MEDIUM,
                    warnings=["Generated response abstained from making factual claims."],
                    needs_correction=False,
                    needs_more_retrieval=False,
                )
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.VERIFIED_WITH_CAVEATS,
                next_action=VerificationNextAction.APPROVE_WITH_CAVEATS,
                confidence=0.65,
                severity=SeverityLevel.LOW,
                warnings=["No atomic factual claims extracted from response."],
                needs_correction=False,
                needs_more_retrieval=False,
            )

        # 3. Conflict analysis: unresolved conflict when answer did not disclose both sides
        unresolved_conflicts = [cf for cf in conflicts if not cf.resolved]
        discloses_conflict = any(
            kw in ans_lower for kw in ("however", "conflict", "contradict", "differs", "whereas", "while ")
        )
        if unresolved_conflicts and not discloses_conflict:
            warnings.append(
                f"Detected {len(unresolved_conflicts)} unresolved cross-document conflict(s) omitted in answer."
            )
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.CONFLICTING_EVIDENCE,
                next_action=(
                    VerificationNextAction.REQUEST_CORRECTION
                    if regeneration_count < max_regeneration_attempts
                    else VerificationNextAction.ESCALATE_HUMAN_REVIEW
                ),
                confidence=0.35,
                severity=SeverityLevel.HIGH,
                warnings=warnings,
                needs_correction=regeneration_count < max_regeneration_attempts,
                needs_more_retrieval=False,
            )

        # 4. Critical claim hard gate (NO AVERAGING AWAY CONTRADICTIONS OR UNSUPPORTED CRITICAL CLAIMS)
        contradicted = [c for c in claim_results if c.verdict == ClaimVerdict.CONTRADICTED]
        unsupported = [c for c in claim_results if c.verdict == ClaimVerdict.UNSUPPORTED]
        insufficient = [c for c in claim_results if c.verdict == ClaimVerdict.INSUFFICIENT_EVIDENCE]
        needs_rev = [c for c in claim_results if c.verdict == ClaimVerdict.NEEDS_REVIEW]
        partial = [c for c in claim_results if c.verdict == ClaimVerdict.PARTIALLY_SUPPORTED]

        critical_exceptions = [
            ex for ex in exceptions if ex.severity in {SeverityLevel.CRITICAL, SeverityLevel.HIGH}
        ]
        bad_citations = [c for c in citation_results if not c.is_valid]

        can_retry = regeneration_count < max_regeneration_attempts

        # Compute non-inflated confidence (dominated by minimum claim confidence when any claim fails)
        confs = [float(c.confidence) for c in claim_results]
        min_conf = min(confs) if confs else 0.0
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        calibrated_conf = round(0.65 * min_conf + 0.35 * avg_conf, 4)

        if contradicted:
            warnings.append(f"{len(contradicted)} claim(s) contradicted by approved evidence.")
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.NEEDS_CORRECTION,
                next_action=(
                    VerificationNextAction.REQUEST_CORRECTION
                    if can_retry
                    else VerificationNextAction.ESCALATE_HUMAN_REVIEW
                ),
                confidence=min(calibrated_conf, 0.25),
                severity=SeverityLevel.CRITICAL,
                warnings=warnings,
                needs_correction=can_retry,
                needs_more_retrieval=False,
            )

        if unsupported:
            warnings.append(f"{len(unsupported)} unsupported claim(s) detected.")
            # If answer has zero supported claims, consider additional retrieval too
            all_unsupported = len(unsupported) + len(insufficient) == len(claim_results)
            return DecisionOutcome(
                overall_status=(
                    OverallVerificationStatus.INSUFFICIENT_EVIDENCE
                    if all_unsupported and not strict_mode
                    else OverallVerificationStatus.NEEDS_CORRECTION
                ),
                next_action=(
                    VerificationNextAction.REQUEST_CORRECTION
                    if can_retry
                    else (
                        VerificationNextAction.ABSTAIN
                        if all_unsupported
                        else VerificationNextAction.ESCALATE_HUMAN_REVIEW
                    )
                ),
                confidence=min(calibrated_conf, 0.35),
                severity=SeverityLevel.HIGH,
                warnings=warnings,
                needs_correction=can_retry,
                needs_more_retrieval=all_unsupported,
            )

        if insufficient:
            warnings.append(f"{len(insufficient)} claim(s) have insufficient evidence coverage.")
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.INSUFFICIENT_EVIDENCE,
                next_action=(
                    VerificationNextAction.REQUEST_ADDITIONAL_RETRIEVAL
                    if not can_retry
                    else VerificationNextAction.REQUEST_CORRECTION
                ),
                confidence=min(calibrated_conf, 0.45),
                severity=SeverityLevel.HIGH,
                warnings=warnings,
                needs_correction=can_retry,
                needs_more_retrieval=True,
            )

        if critical_exceptions:
            warnings.append(f"{len(critical_exceptions)} important policy exception(s)/condition(s) omitted.")
            if strict_mode and can_retry:
                return DecisionOutcome(
                    overall_status=OverallVerificationStatus.NEEDS_CORRECTION,
                    next_action=VerificationNextAction.REQUEST_CORRECTION,
                    confidence=min(calibrated_conf, 0.55),
                    severity=SeverityLevel.HIGH,
                    warnings=warnings,
                    needs_correction=True,
                    needs_more_retrieval=False,
                )
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.VERIFIED_WITH_CAVEATS,
                next_action=VerificationNextAction.APPROVE_WITH_CAVEATS,
                confidence=min(calibrated_conf, 0.72),
                severity=SeverityLevel.HIGH,
                warnings=warnings,
                needs_correction=False,
                needs_more_retrieval=False,
            )

        if bad_citations and require_citations:
            warnings.append(f"{len(bad_citations)} citation validation failure(s) detected.")
            if can_retry:
                return DecisionOutcome(
                    overall_status=OverallVerificationStatus.NEEDS_CORRECTION,
                    next_action=VerificationNextAction.REQUEST_CORRECTION,
                    confidence=min(calibrated_conf, 0.55),
                    severity=SeverityLevel.HIGH,
                    warnings=warnings,
                    needs_correction=True,
                    needs_more_retrieval=False,
                )
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.NEEDS_CORRECTION,
                next_action=VerificationNextAction.ESCALATE_HUMAN_REVIEW,
                confidence=min(calibrated_conf, 0.45),
                severity=SeverityLevel.HIGH,
                warnings=warnings,
                needs_correction=False,
                needs_more_retrieval=False,
            )

        if needs_rev or partial or unresolved_conflicts or exceptions:
            if needs_rev:
                warnings.append(f"{len(needs_rev)} claim(s) flagged for review (e.g., ambiguous date).")
            if partial:
                warnings.append(f"{len(partial)} claim(s) only partially supported.")
            if unresolved_conflicts:
                warnings.append("Answer includes unresolved cross-document conflict caveats.")
            return DecisionOutcome(
                overall_status=OverallVerificationStatus.VERIFIED_WITH_CAVEATS,
                next_action=VerificationNextAction.APPROVE_WITH_CAVEATS,
                confidence=min(calibrated_conf, 0.85),
                severity=SeverityLevel.MEDIUM,
                warnings=warnings,
                needs_correction=False,
                needs_more_retrieval=False,
            )

        # 5. All claims and citations verified cleanly!
        return DecisionOutcome(
            overall_status=OverallVerificationStatus.VERIFIED,
            next_action=VerificationNextAction.APPROVE_DELIVERY,
            confidence=max(0.75, calibrated_conf),
            severity=SeverityLevel.LOW,
            warnings=warnings,
            needs_correction=False,
            needs_more_retrieval=False,
        )
