"""Typed LangGraph State Definition for Agent 12 Evidence Evaluation & Adaptive Loop."""
from typing import Any, Dict, List, Optional, TypedDict

from agents.agent_12_evidence_evaluation_adaptive.app.config.policies import TenantPolicyConfig
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    AuthorityEvaluationSummary,
    ContradictionSummary,
    CoverageEvaluationSummary,
    FreshnessEvaluationSummary,
    PreprocessedEvidence,
    RedundancySummary,
    RelevanceEvaluationSummary,
    SelfRagReflectionSignals,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
    Agent12EvaluateRequest,
    DecompositionComponentInput,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import (
    AbstentionGuidance,
    AdaptiveActionPlan,
    AgentStatus,
    EvaluationDecision,
    SelectedEvidenceItem,
    SufficiencyBreakdown,
)
from agents.agent_12_evidence_evaluation_adaptive.app.services.retrieval_retry_manager import RetryGuardDecision


class Agent12GraphState(TypedDict, total=False):
    request: Agent12EvaluateRequest
    verified_tenant_id: Optional[str]
    policy: TenantPolicyConfig
    evaluation_id: str
    trace_id: str
    checkpoint_id: str
    security_blocked: bool
    security_error_message: Optional[str]
    retry_guard: RetryGuardDecision

    usable_chunks: List[PreprocessedEvidence]
    invalid_chunks: List[PreprocessedEvidence]
    exact_duplicate_count: int
    security_blocked_ids: List[str]

    relevance_summary: RelevanceEvaluationSummary
    coverage_summary: CoverageEvaluationSummary
    resolved_components: List[DecompositionComponentInput]
    redundancy_summary: RedundancySummary
    retained_chunks: List[PreprocessedEvidence]
    contradiction_summary: ContradictionSummary
    authority_summary: AuthorityEvaluationSummary
    freshness_summary: FreshnessEvaluationSummary
    sufficiency_breakdown: SufficiencyBreakdown
    decision: EvaluationDecision
    status: AgentStatus

    reflection_signals: SelfRagReflectionSignals
    adaptive_action: AdaptiveActionPlan
    selected_evidence: List[SelectedEvidenceItem]
    rejected_evidence_ids: List[str]
    abstention_guidance: AbstentionGuidance

    # Upstream optional context used ONLY when triggering Agent 7 reformulation
    validated_query_obj: Optional[Any]
    routing_plan_obj: Optional[Any]

    audit_trail: List[Dict[str, Any]]
    node_timings_ms: Dict[str, float]
