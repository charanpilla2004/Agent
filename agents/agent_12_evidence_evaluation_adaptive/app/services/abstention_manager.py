"""Section 16: Abstention, Partial-Answer Eligibility & Escalation Guidance Manager."""
from typing import List

from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    ContradictionSummary,
    CoverageEvaluationSummary,
    FreshnessEvaluationSummary,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import (
    AbstentionGuidance,
    EvaluationDecision,
    SufficiencyBreakdown,
)


class AbstentionManager:
    """Produces safe, zero-fabrication abstention or scoped partial-generation instructions."""

    @staticmethod
    def build_guidance(
        *,
        decision: EvaluationDecision,
        sufficiency: SufficiencyBreakdown,
        coverage: CoverageEvaluationSummary,
        contradictions: ContradictionSummary,
        freshness: FreshnessEvaluationSummary,
        security_blocked: bool,
    ) -> AbstentionGuidance:
        covered_q = [c.question_text for c in coverage.components if c.covered]
        missing_q = [c.question_text for c in coverage.components if not c.covered]
        conflict_topics = [rec.topic_key for rec in contradictions.records if rec.resolution_status.value == "UNRESOLVED_CONFLICT"]

        if security_blocked or decision == EvaluationDecision.REJECT_UNAUTHORIZED:
            return AbstentionGuidance(
                abstain=True,
                partial_allowed=False,
                escalation_required=True,
                reason_code="TENANT_SECURITY_BLOCK",
                user_safe_message="Request blocked due to tenant authorization scope validation failure.",
                covered_questions=[],
                missing_questions=missing_q,
                conflicting_topics=[],
            )

        if decision == EvaluationDecision.ESCALATE:
            return AbstentionGuidance(
                abstain=True,
                partial_allowed=False,
                escalation_required=True,
                reason_code="UNRESOLVED_CONFLICT_ESCALATION",
                user_safe_message=(
                    "Conflicting authoritative policies were found that cannot be automatically resolved "
                    f"({', '.join(conflict_topics) or 'policy rules'}). Escalating for compliance review."
                ),
                covered_questions=covered_q,
                missing_questions=missing_q,
                conflicting_topics=conflict_topics,
            )

        if decision == EvaluationDecision.ABSTAIN:
            gates = sufficiency.hard_gates_triggered
            if "UNAPPROVED_DRAFT_ONLY" in gates:
                reason_code = "DRAFT_ONLY_NOT_AUTHORIZED"
                msg = "Only unapproved draft documents were found for your question; no verified official policy could be confirmed."
            elif "NO_CURRENT_VALID_EVIDENCE" in gates:
                reason_code = "EXPIRED_OR_REVOKED_EVIDENCE"
                msg = (
                    f"Retrieved policy evidence is expired, revoked, or not yet effective "
                    f"(expired={freshness.expired_count}, revoked={freshness.revoked_count})."
                )
            else:
                reason_code = "INSUFFICIENT_VERIFIED_EVIDENCE"
                msg = "Insufficient verified company evidence was found to answer this question reliably without speculation."
            return AbstentionGuidance(
                abstain=True,
                partial_allowed=False,
                escalation_required=False,
                reason_code=reason_code,
                user_safe_message=msg,
                covered_questions=covered_q,
                missing_questions=missing_q,
                conflicting_topics=conflict_topics,
            )

        if decision == EvaluationDecision.PARTIAL_GENERATION:
            return AbstentionGuidance(
                abstain=False,
                partial_allowed=True,
                escalation_required=False,
                reason_code="PARTIAL_COVERAGE_VERIFIED",
                user_safe_message=(
                    "Verified evidence was found for part of your request, while the remaining items "
                    f"lack verified documentation ({'; '.join(missing_q) or 'unspecified sub-part'})."
                ),
                covered_questions=covered_q,
                missing_questions=missing_q,
                conflicting_topics=conflict_topics,
            )

        return AbstentionGuidance(
            abstain=False,
            partial_allowed=True,
            escalation_required=False,
            reason_code="NONE",
            user_safe_message="",
            covered_questions=covered_q,
            missing_questions=missing_q,
            conflicting_topics=conflict_topics,
        )
