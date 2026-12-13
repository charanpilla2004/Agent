"""Section 11: Evidence Sufficiency Scoring Engine & Non-Overridable Hard Gates."""
from typing import List, Optional, Tuple

from agents.agent_12_evidence_evaluation_adaptive.app.config.policies import TenantPolicyConfig
from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    AuthorityEvaluationSummary,
    ContradictionSummary,
    CoverageEvaluationSummary,
    CragLabel,
    FreshnessEvaluationSummary,
    RedundancySummary,
    RelevanceEvaluationSummary,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import (
    EvaluationDecision,
    SufficiencyBreakdown,
)


class SufficiencyEvaluator:
    """Computes configurable weighted sufficiency score & enforces hard security/safety gates."""

    @staticmethod
    def evaluate(
        *,
        policy: TenantPolicyConfig,
        security_blocked: bool,
        relevance: RelevanceEvaluationSummary,
        coverage: CoverageEvaluationSummary,
        contradictions: ContradictionSummary,
        authority: AuthorityEvaluationSummary,
        freshness: FreshnessEvaluationSummary,
        redundancy: RedundancySummary,
        valid_evidence_count: int,
        retries_exhausted: bool,
        allow_partial_answer: bool,
        domain: Optional[str] = None,
    ) -> Tuple[SufficiencyBreakdown, EvaluationDecision]:
        if security_blocked:
            return (
                SufficiencyBreakdown(
                    overall_score=0.0,
                    consistency_score=0.0,
                    weights_used=policy.weights.normalized(),
                    hard_gates_triggered=["SECURITY_TENANT_MISMATCH"],
                    crag_label=CragLabel.INCORRECT,
                ),
                EvaluationDecision.REJECT_UNAUTHORIZED,
            )

        w = policy.weights.normalized()
        cov_s = coverage.weighted_coverage
        rel_s = relevance.aggregate_relevance_score
        con_s = contradictions.consistency_score
        auth_s = authority.aggregate_authority_score
        fresh_s = freshness.aggregate_freshness_score
        div_s = redundancy.diversity_score

        overall = round(
            w["coverage"] * cov_s
            + w["relevance"] * rel_s
            + w["consistency"] * con_s
            + w["authority"] * auth_s
            + w["freshness"] * fresh_s
            + w["diversity"] * div_s,
            4,
        )

        gates: List[str] = []

        if valid_evidence_count == 0:
            gates.append("NO_VALID_EVIDENCE")
        if coverage.critical_components_missing:
            gates.append("MISSING_CRITICAL_COMPONENTS")
        if contradictions.unresolved_critical_count > 0:
            gates.append("UNRESOLVED_CRITICAL_CONTRADICTION")
        if rel_s < policy.crag_incorrect_threshold:
            gates.append("POOR_RELEVANCE")

        if authority.has_unapproved_draft_only and not policy.allow_draft_when_no_approved:
            gates.append("UNAPPROVED_DRAFT_ONLY")

        # All retrieved chunks invalid lifecycle (revoked / non-historical expired / future-only)
        invalid_lifecycle_total = freshness.revoked_count + (
            0 if freshness.historical_query_detected else (freshness.expired_count + freshness.superseded_count)
        ) + freshness.future_effective_count
        if valid_evidence_count > 0 and freshness.current_count == 0 and invalid_lifecycle_total >= valid_evidence_count:
            gates.append("NO_CURRENT_VALID_EVIDENCE")

        # Strict CRAG label assignment
        if (
            overall >= settings.SUFFICIENCY_PASS_THRESHOLD
            and rel_s >= policy.crag_correct_threshold
            and not gates
        ):
            crag = CragLabel.CORRECT
        elif (
            "POOR_RELEVANCE" in gates
            or "NO_VALID_EVIDENCE" in gates
            or rel_s < policy.crag_incorrect_threshold
        ):
            crag = CragLabel.INCORRECT
        else:
            crag = CragLabel.AMBIGUOUS

        # Decision selection respecting non-overridable hard gates
        if "UNRESOLVED_CRITICAL_CONTRADICTION" in gates:
            decision = (
                EvaluationDecision.ESCALATE
                if retries_exhausted
                else EvaluationDecision.ADAPTIVE_RETRIEVE_MORE
            )
        elif not gates and overall >= settings.SUFFICIENCY_PASS_THRESHOLD and coverage.supported_required_components == coverage.total_required_components:
            decision = EvaluationDecision.PASS_TO_GENERATION
        elif not retries_exhausted:
            if "POOR_RELEVANCE" in gates or "NO_VALID_EVIDENCE" in gates:
                decision = EvaluationDecision.REFORMULATE_AND_RETRY
            else:
                decision = EvaluationDecision.ADAPTIVE_RETRIEVE_MORE
        else:
            # Retries exhausted -> evaluate eligibility for safe partial vs abstention/escalation
            can_partial = (
                allow_partial_answer
                and policy.allow_partial_answer
                and valid_evidence_count > 0
                and coverage.supported_required_components >= 1
                and "NO_CURRENT_VALID_EVIDENCE" not in gates
                and "UNAPPROVED_DRAFT_ONLY" not in gates
                and "UNRESOLVED_CRITICAL_CONTRADICTION" not in gates
                and "POOR_RELEVANCE" not in gates
                and overall >= settings.SUFFICIENCY_PARTIAL_THRESHOLD
            )
            if can_partial:
                decision = EvaluationDecision.PARTIAL_GENERATION
            elif contradictions.unresolved_critical_count > 0:
                decision = EvaluationDecision.ESCALATE
            else:
                decision = EvaluationDecision.ABSTAIN

        breakdown = SufficiencyBreakdown(
            overall_score=overall,
            coverage_score=round(cov_s, 4),
            relevance_score=round(rel_s, 4),
            consistency_score=round(con_s, 4),
            authority_score=round(auth_s, 4),
            freshness_score=round(fresh_s, 4),
            diversity_score=round(div_s, 4),
            weights_used=w,
            hard_gates_triggered=gates,
            crag_label=crag,
        )
        return breakdown, decision
