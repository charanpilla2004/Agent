"""Sections 12 & 13: Adaptive Retrieval Controller, CRAG Knowledge Refinement & Self-RAG Reflection."""
import re
from typing import Dict, List

from agents.agent_12_evidence_evaluation_adaptive.app.config.policies import TenantPolicyConfig
from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    AuthorityEvaluationSummary,
    ChunkAuthorityAssessment,
    ChunkFreshnessAssessment,
    ChunkRelevanceResult,
    ContradictionSummary,
    CoverageEvaluationSummary,
    CragLabel,
    FreshnessEvaluationSummary,
    FreshnessStatus,
    PreprocessedEvidence,
    RedundancySummary,
    RelevanceBand,
    RelevanceEvaluationSummary,
    SelfRagIsRelToken,
    SelfRagIsSupToken,
    SelfRagIsUseToken,
    SelfRagReflectionSignals,
    SelfRagRetrieveToken,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import (
    AdaptiveActionPlan,
    AdaptiveRetrievalStrategy,
    EvaluationDecision,
    SelectedEvidenceItem,
)

_IDENTIFIER_QUERY_RE = re.compile(r"\b(?:clause|section|inv-\d+|emp-\d+|gstin|pan|\d+\.\d+(?:\.\d+)?)\b", re.IGNORECASE)


class AdaptiveRetrievalController:
    """Computes Self-RAG reflection signals, CRAG evidence refinement/stripping, and targeted next-step strategy."""

    @staticmethod
    def compute_self_rag_signals(
        *,
        valid_evidence_count: int,
        relevance: RelevanceEvaluationSummary,
        coverage: CoverageEvaluationSummary,
        contradictions: ContradictionSummary,
        decision: EvaluationDecision,
    ) -> SelfRagReflectionSignals:
        if valid_evidence_count == 0:
            return SelfRagReflectionSignals(
                retrieve=SelfRagRetrieveToken.RETRIEVE,
                is_rel=SelfRagIsRelToken.IRRELEVANT,
                is_sup=SelfRagIsSupToken.NO_SUPPORT,
                is_use=SelfRagIsUseToken.LOW,
                rationale="No valid evidence retrieved; further retrieval needed.",
            )

        if relevance.high_count > 0:
            is_rel = SelfRagIsRelToken.RELEVANT
        elif relevance.medium_count > 0:
            is_rel = SelfRagIsRelToken.PARTIALLY_RELEVANT
        else:
            is_rel = SelfRagIsRelToken.IRRELEVANT

        if contradictions.unresolved_critical_count > 0:
            is_sup = SelfRagIsSupToken.CONTRADICTED
        elif coverage.supported_required_components >= max(1, coverage.total_required_components) and not coverage.critical_components_missing:
            is_sup = SelfRagIsSupToken.FULLY_SUPPORTED
        elif coverage.supported_required_components > 0:
            is_sup = SelfRagIsSupToken.PARTIALLY_SUPPORTED
        else:
            is_sup = SelfRagIsSupToken.NO_SUPPORT

        if decision == EvaluationDecision.PASS_TO_GENERATION:
            retrieve = SelfRagRetrieveToken.NO_RETRIEVE
            is_use = SelfRagIsUseToken.HIGH
        elif decision == EvaluationDecision.PARTIAL_GENERATION:
            retrieve = SelfRagRetrieveToken.NO_RETRIEVE
            is_use = SelfRagIsUseToken.MEDIUM
        elif decision in (EvaluationDecision.ADAPTIVE_RETRIEVE_MORE, EvaluationDecision.REFORMULATE_AND_RETRY):
            retrieve = SelfRagRetrieveToken.RETRIEVE
            is_use = SelfRagIsUseToken.LOW
        else:
            retrieve = SelfRagRetrieveToken.NO_RETRIEVE
            is_use = SelfRagIsUseToken.LOW

        return SelfRagReflectionSignals(
            retrieve=retrieve,
            is_rel=is_rel,
            is_sup=is_sup,
            is_use=is_use,
            rationale=(
                f"CRAG/Self-RAG: rel={is_rel.value}, sup={is_sup.value}, "
                f"use={is_use.value}, next={decision.value}"
            ),
        )

    @staticmethod
    def build_action_plan(
        *,
        original_query: str,
        decision: EvaluationDecision,
        crag_label: CragLabel,
        relevance: RelevanceEvaluationSummary,
        coverage: CoverageEvaluationSummary,
        redundancy: RedundancySummary,
        authority: AuthorityEvaluationSummary,
        freshness: FreshnessEvaluationSummary,
        contradictions: ContradictionSummary,
        allow_external_fallback: bool,
        retries_exhausted: bool,
        stop_reason: str | None = None,
    ) -> AdaptiveActionPlan:
        if decision not in (EvaluationDecision.ADAPTIVE_RETRIEVE_MORE, EvaluationDecision.REFORMULATE_AND_RETRY):
            return AdaptiveActionPlan(
                should_retry=False,
                strategy=AdaptiveRetrievalStrategy.NONE,
                reason=stop_reason or f"Terminal or sufficient evaluation decision: {decision.value}",
                target_missing_components=list(coverage.missing_question_texts),
                stop_reason=stop_reason,
            )

        has_identifier = bool(_IDENTIFIER_QUERY_RE.search(original_query or ""))
        missing_texts = list(coverage.missing_question_texts or [])

        # Prioritize root cause of evaluation failure
        if authority.has_unapproved_draft_only:
            return AdaptiveActionPlan(
                should_retry=True,
                strategy=AdaptiveRetrievalStrategy.AUTHORITATIVE_SOURCE_RETRIEVAL,
                reason="Retrieved evidence contains unapproved drafts only; filter to official approved documents.",
                target_missing_components=missing_texts,
                metadata_filters_patch={"approval_status": "APPROVED", "exclude_drafts": True},
                suggested_top_k=12,
                prefer_authoritative_only=True,
            )

        if freshness.historical_query_detected and (freshness.current_count == 0 or freshness.superseded_count > 0):
            return AdaptiveActionPlan(
                should_retry=True,
                strategy=AdaptiveRetrievalStrategy.HISTORICAL_VERSION_RETRIEVAL,
                reason="Historical query requires prior effective/archived document versions.",
                target_missing_components=missing_texts,
                metadata_filters_patch={"include_historical_versions": True},
                suggested_top_k=12,
                prefer_historical_versions=True,
            )

        if (freshness.expired_count > 0 or freshness.superseded_count > 0) and freshness.current_count == 0:
            return AdaptiveActionPlan(
                should_retry=True,
                strategy=AdaptiveRetrievalStrategy.AUTHORITATIVE_SOURCE_RETRIEVAL,
                reason="Retrieved chunks are expired/superseded; restrict to active current versions.",
                target_missing_components=missing_texts,
                metadata_filters_patch={"document_status": "ACTIVE", "exclude_superseded": True},
                suggested_top_k=12,
                prefer_authoritative_only=True,
            )

        if contradictions.unresolved_critical_count > 0:
            return AdaptiveActionPlan(
                should_retry=True,
                strategy=AdaptiveRetrievalStrategy.AUTHORITATIVE_SOURCE_RETRIEVAL,
                reason="Unresolved critical contradiction detected; seek higher-authority or newer effective clarification.",
                target_missing_components=missing_texts,
                metadata_filters_patch={"approval_status": "APPROVED", "sort_by": "effective_from_desc"},
                suggested_top_k=15,
                prefer_authoritative_only=True,
            )

        if has_identifier and (crag_label == CragLabel.INCORRECT or missing_texts):
            return AdaptiveActionPlan(
                should_retry=True,
                strategy=AdaptiveRetrievalStrategy.SPARSE_RETRIEVAL,
                reason="Query contains exact clause/code identifiers; prioritize BM25 exact lexical match.",
                target_missing_components=missing_texts,
                suggested_top_k=15,
                prefer_exact_keyword=True,
            )

        if crag_label == CragLabel.INCORRECT or decision == EvaluationDecision.REFORMULATE_AND_RETRY:
            if allow_external_fallback and settings.EXTERNAL_SEARCH_ENABLED and retries_exhausted:
                return AdaptiveActionPlan(
                    should_retry=True,
                    strategy=AdaptiveRetrievalStrategy.WEB_OR_EXTERNAL_FALLBACK,
                    reason="Tenant corpus yielded incorrect evidence; controlled external fallback permitted.",
                    target_missing_components=missing_texts,
                    external_fallback_allowed=True,
                )
            return AdaptiveActionPlan(
                should_retry=True,
                strategy=AdaptiveRetrievalStrategy.REFORMULATE_QUERY,
                reason="Low relevance / zero component coverage; trigger Agent 07 targeted query reformulation.",
                target_missing_components=missing_texts or [original_query],
                suggested_top_k=14,
            )

        # Ambiguous / missing parts -> Hybrid wider expansion or dense semantic expansion
        strategy = (
            AdaptiveRetrievalStrategy.DENSE_RETRIEVAL
            if redundancy.duplicate_heavy
            else AdaptiveRetrievalStrategy.HYBRID_RETRIEVAL
        )
        return AdaptiveActionPlan(
            should_retry=True,
            strategy=strategy,
            reason=(
                "Duplicate-heavy retrieval or partial coverage; diversify and widen retrieval for missing components."
            ),
            target_missing_components=missing_texts,
            suggested_top_k=16,
        )

    @staticmethod
    def select_evidence_for_generation(
        *,
        retained_chunks: List[PreprocessedEvidence],
        relevance: RelevanceEvaluationSummary,
        authority: AuthorityEvaluationSummary,
        freshness: FreshnessEvaluationSummary,
        contradictions: ContradictionSummary,
        policy: TenantPolicyConfig,
        decision: EvaluationDecision,
        max_selected: int = settings.MAX_EVIDENCE_FOR_GENERATION,
    ) -> tuple[List[SelectedEvidenceItem], List[str]]:
        if decision in (EvaluationDecision.ABSTAIN, EvaluationDecision.ESCALATE, EvaluationDecision.REJECT_UNAUTHORIZED):
            return [], [c.chunk_id for c in retained_chunks]

        rel_map: Dict[str, ChunkRelevanceResult] = {r.chunk_id: r for r in relevance.chunk_results}
        auth_map: Dict[str, ChunkAuthorityAssessment] = {a.chunk_id: a for a in authority.assessments}
        fresh_map: Dict[str, ChunkFreshnessAssessment] = {f.chunk_id: f for f in freshness.assessments}

        # Exclude chunks explicitly overridden by higher authority / newer version in resolved conflicts
        overridden_ids = {
            (rec.chunk_id_b if rec.winning_chunk_id == rec.chunk_id_a else rec.chunk_id_a)
            for rec in contradictions.records
            if rec.winning_chunk_id is not None
        }

        selected: List[SelectedEvidenceItem] = []
        rejected: List[str] = []

        # If strong evidence exists, exclude noisy low-relevance chunks from unrelated documents
        top_rel = max((rel_map[c.chunk_id].calibrated_score for c in retained_chunks if c.chunk_id in rel_map), default=0.0)
        covered_elsewhere = {
            cid
            for c in retained_chunks
            if c.chunk_id in rel_map and rel_map[c.chunk_id].calibrated_score >= max(0.45, top_rel * 0.60)
            for cid in rel_map[c.chunk_id].supported_components
        }

        for chunk in retained_chunks:
            r = rel_map.get(chunk.chunk_id)
            a = auth_map.get(chunk.chunk_id)
            f = fresh_map.get(chunk.chunk_id)

            if r and r.relevance_band == RelevanceBand.IRRELEVANT:
                rejected.append(chunk.chunk_id)
                continue
            if (
                r
                and top_rel >= settings.MEDIUM_RELEVANCE_THRESHOLD
                and r.relevance_band == RelevanceBand.LOW
                and r.calibrated_score < max(0.35, top_rel * 0.58)
                and not any(cid not in covered_elsewhere for cid in r.supported_components)
            ):
                rejected.append(chunk.chunk_id)
                continue
            if chunk.chunk_id in overridden_ids:
                rejected.append(chunk.chunk_id)
                continue
            if f and f.freshness_status in (FreshnessStatus.REVOKED, FreshnessStatus.FUTURE_EFFECTIVE):
                rejected.append(chunk.chunk_id)
                continue
            if f and not freshness.historical_query_detected and f.freshness_status == FreshnessStatus.EXPIRED:
                rejected.append(chunk.chunk_id)
                continue
            if a and a.is_draft and not policy.allow_draft_when_no_approved:
                rejected.append(chunk.chunk_id)
                continue

            selected.append(
                SelectedEvidenceItem(
                    chunk_id=chunk.chunk_id,
                    parent_chunk_id=chunk.parent_chunk_id,
                    document_id=chunk.document_id,
                    tenant_id=chunk.tenant_id,
                    knowledge_base_id=chunk.knowledge_base_id,
                    text=chunk.original_text,
                    content_hash=chunk.content_hash,
                    relevance_band=r.relevance_band.value if r else RelevanceBand.MEDIUM.value,
                    relevance_score=r.calibrated_score if r else 0.5,
                    authority_label=a.authority_label.value if a else "UNKNOWN",
                    freshness_status=f.freshness_status.value if f else "UNKNOWN",
                    supported_components=list(r.supported_components) if r else [],
                    retrieval_source=chunk.retrieval_source,
                    external_source=chunk.external_source,
                    citation_metadata={
                        "document_version": chunk.document_version,
                        "document_type": chunk.document_type,
                        "page_number": chunk.page_number,
                        "section_metadata": chunk.section_metadata,
                        "effective_from": chunk.effective_from,
                        "effective_to": chunk.effective_to,
                        "external_source": chunk.external_source,
                    },
                )
            )
            if len(selected) >= max_selected:
                break

        return selected, rejected
