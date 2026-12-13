"""Section 9: Tenant-Configurable Source Authority Evaluator."""
from typing import Dict, List

from agents.agent_12_evidence_evaluation_adaptive.app.config.policies import DEFAULT_AUTHORITY_TIERS, TenantPolicyConfig
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    AuthorityEvaluationSummary,
    AuthorityTierLabel,
    ChunkAuthorityAssessment,
    PreprocessedEvidence,
)


_DOC_TYPE_AUTHORITY_MAP: Dict[str, str] = {
    "STATUTORY_LAW": "STATUTORY_LAW",
    "REGULATION": "REGULATORY_DIRECTIVE",
    "LAW": "STATUTORY_LAW",
    "OFFICIAL_POLICY": "OFFICIAL_POLICY",
    "HR_POLICY": "OFFICIAL_POLICY",
    "LEAVE_POLICY": "OFFICIAL_POLICY",
    "SECURITY_POLICY": "OFFICIAL_POLICY",
    "POLICY": "OFFICIAL_POLICY",
    "CONTRACT": "EXECUTED_CONTRACT",
    "MSA": "MSA",
    "SOW": "SOW",
    "SOP": "SOP",
    "HANDBOOK": "HANDBOOK",
    "WIKI": "INTERNAL_WIKI",
    "KB_ARTICLE": "KB_ARTICLE",
    "MEMO": "MEMO",
    "MEETING_NOTE": "MEETING_NOTE",
    "DRAFT": "DRAFT",
}

_TIER_TO_SCORE: Dict[int, float] = {
    1: 1.00,
    2: 0.92,
    3: 0.78,
    4: 0.58,
    5: 0.35,
    6: 0.15,
}


class AuthorityEvaluator:
    """Evaluates document authority against configurable tenant policy (never promotes drafts to official policy)."""

    @staticmethod
    def evaluate(
        *,
        chunks: List[PreprocessedEvidence],
        policy: TenantPolicyConfig,
    ) -> AuthorityEvaluationSummary:
        if not chunks:
            return AuthorityEvaluationSummary()

        assessments: List[ChunkAuthorityAssessment] = []
        unknown_count = 0
        draft_count = 0
        approved_or_official_count = 0

        for c in chunks:
            stat = (c.approval_status or c.document_status or "").strip().upper()
            explicit_draft = bool(c.is_draft) or stat in ("DRAFT", "UNAPPROVED", "PENDING_REVIEW", "WIP")
            explicit_approved = stat in ("APPROVED", "PUBLISHED", "EXECUTED", "ACTIVE", "RATIFIED") and not explicit_draft

            raw_level = (c.authority_level or "").strip().upper()
            raw_doc_type = (c.document_type or "").strip().upper()

            if explicit_draft:
                tier = 6
                label = AuthorityTierLabel.UNAPPROVED_DRAFT
                source = "approval_status_draft"
                draft_count += 1
            elif c.authority_tier is not None:
                tier = max(1, min(6, int(c.authority_tier)))
                label = (
                    AuthorityTierLabel.HIGH_OFFICIAL if tier <= 2 else
                    AuthorityTierLabel.MEDIUM_POLICY if tier == 3 else
                    AuthorityTierLabel.LOW_INFORMAL if tier <= 5 else
                    AuthorityTierLabel.UNAPPROVED_DRAFT
                )
                source = "explicit_authority_tier"
                if tier <= 3:
                    approved_or_official_count += 1
            elif raw_level and raw_level in policy.authority_tiers:
                tier = policy.authority_tiers[raw_level]
                label = (
                    AuthorityTierLabel.HIGH_OFFICIAL if tier <= 2 else
                    AuthorityTierLabel.MEDIUM_POLICY if tier == 3 else
                    AuthorityTierLabel.LOW_INFORMAL if tier <= 5 else
                    AuthorityTierLabel.UNAPPROVED_DRAFT
                )
                source = f"authority_level:{raw_level}"
                if tier <= 3:
                    approved_or_official_count += 1
            elif raw_doc_type and raw_doc_type in _DOC_TYPE_AUTHORITY_MAP:
                mapped = _DOC_TYPE_AUTHORITY_MAP[raw_doc_type]
                tier = policy.authority_tiers.get(mapped, DEFAULT_AUTHORITY_TIERS.get(mapped, 5))
                label = (
                    AuthorityTierLabel.HIGH_OFFICIAL if tier <= 2 else
                    AuthorityTierLabel.MEDIUM_POLICY if tier == 3 else
                    AuthorityTierLabel.LOW_INFORMAL if tier <= 5 else
                    AuthorityTierLabel.UNAPPROVED_DRAFT
                )
                source = f"document_type:{raw_doc_type}"
                if tier <= 3:
                    approved_or_official_count += 1
            elif explicit_approved:
                tier = 3
                label = AuthorityTierLabel.MEDIUM_POLICY
                source = f"status:{stat}"
                approved_or_official_count += 1
            else:
                tier = 5
                label = AuthorityTierLabel.UNKNOWN
                source = "missing_authority_metadata"
                unknown_count += 1

            score = _TIER_TO_SCORE.get(tier, 0.35)
            # If status is explicitly approved statutory/official policy, slight safeguard
            if explicit_approved and tier <= 2:
                score = min(1.0, score + 0.04)

            assessments.append(
                ChunkAuthorityAssessment(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    authority_label=label,
                    authority_tier=tier,
                    authority_score=round(score, 4),
                    is_approved=True if explicit_approved else (False if explicit_draft else None),
                    is_draft=explicit_draft,
                    authority_source=source,
                    reason=f"Tier {tier} ({label.value}) from {source}",
                )
            )

        best_label = min(assessments, key=lambda a: a.authority_tier).authority_label
        scores = sorted((a.authority_score for a in assessments), reverse=True)[:5]
        agg_score = round(sum(scores) / len(scores), 4) if scores else 0.0
        has_draft_only = draft_count > 0 and approved_or_official_count == 0 and unknown_count == 0

        return AuthorityEvaluationSummary(
            aggregate_authority_score=agg_score,
            highest_authority_label=best_label,
            has_unapproved_draft_only=has_draft_only,
            unknown_authority_count=unknown_count,
            assessments=assessments,
        )
