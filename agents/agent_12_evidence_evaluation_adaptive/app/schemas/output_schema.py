"""Canonical Agent 12 Response & Decision Contracts for Downstream Generation & Orchestrator."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    AuthorityEvaluationSummary,
    ContradictionSummary,
    CoverageEvaluationSummary,
    CragLabel,
    FreshnessEvaluationSummary,
    RedundancySummary,
    RelevanceEvaluationSummary,
    SelfRagReflectionSignals,
)


class AgentStatus(str, Enum):
    SUCCESS = "SUCCESS"
    SECURITY_BLOCKED = "SECURITY_BLOCKED"
    ADAPTIVE_RETRY_REQUIRED = "ADAPTIVE_RETRY_REQUIRED"
    PARTIAL_EVIDENCE = "PARTIAL_EVIDENCE"
    INSUFFICIENT_ABSTAIN = "INSUFFICIENT_ABSTAIN"
    ESCALATION_REQUIRED = "ESCALATION_REQUIRED"
    FAILED = "FAILED"


class EvaluationDecision(str, Enum):
    PASS_TO_GENERATION = "PASS_TO_GENERATION"
    ADAPTIVE_RETRIEVE_MORE = "ADAPTIVE_RETRIEVE_MORE"
    REFORMULATE_AND_RETRY = "REFORMULATE_AND_RETRY"
    PARTIAL_GENERATION = "PARTIAL_GENERATION"
    ABSTAIN = "ABSTAIN"
    ESCALATE = "ESCALATE"
    REJECT_UNAUTHORIZED = "REJECT_UNAUTHORIZED"


class AdaptiveRetrievalStrategy(str, Enum):
    NONE = "NONE"
    DENSE_RETRIEVAL = "DENSE_RETRIEVAL"
    SPARSE_RETRIEVAL = "SPARSE_RETRIEVAL"
    HYBRID_RETRIEVAL = "HYBRID_RETRIEVAL"
    AUTHORITATIVE_SOURCE_RETRIEVAL = "AUTHORITATIVE_SOURCE_RETRIEVAL"
    HISTORICAL_VERSION_RETRIEVAL = "HISTORICAL_VERSION_RETRIEVAL"
    REFORMULATE_QUERY = "REFORMULATE_QUERY"
    WEB_OR_EXTERNAL_FALLBACK = "WEB_OR_EXTERNAL_FALLBACK"


class SufficiencyBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    overall_score: float = 0.0
    coverage_score: float = 0.0
    relevance_score: float = 0.0
    consistency_score: float = 1.0
    authority_score: float = 0.0
    freshness_score: float = 0.0
    diversity_score: float = 0.0
    weights_used: Dict[str, float] = Field(default_factory=dict)
    hard_gates_triggered: List[str] = Field(default_factory=list)
    crag_label: CragLabel = CragLabel.INCORRECT


class AdaptiveActionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    should_retry: bool = False
    strategy: AdaptiveRetrievalStrategy = AdaptiveRetrievalStrategy.NONE
    reason: str = ""
    target_missing_components: List[str] = Field(default_factory=list)
    reformulated_queries: List[str] = Field(default_factory=list)
    metadata_filters_patch: Dict[str, Any] = Field(default_factory=dict)
    suggested_top_k: int = 10
    prefer_exact_keyword: bool = False
    prefer_authoritative_only: bool = False
    prefer_historical_versions: bool = False
    external_fallback_allowed: bool = False
    stop_reason: Optional[str] = None


class SelectedEvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    parent_chunk_id: Optional[str] = None
    document_id: str
    tenant_id: str
    knowledge_base_id: Optional[str] = None
    text: str
    content_hash: str
    relevance_band: str
    relevance_score: float
    authority_label: str
    freshness_status: str
    supported_components: List[str] = Field(default_factory=list)
    retrieval_source: str = "hybrid"
    external_source: bool = False
    citation_metadata: Dict[str, Any] = Field(default_factory=dict)


class AbstentionGuidance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    abstain: bool = False
    partial_allowed: bool = False
    escalation_required: bool = False
    reason_code: str = "NONE"
    user_safe_message: str = ""
    covered_questions: List[str] = Field(default_factory=list)
    missing_questions: List[str] = Field(default_factory=list)
    conflicting_topics: List[str] = Field(default_factory=list)


class EvaluationMetricsSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_evidence_count: int = 0
    valid_evidence_count: int = 0
    invalid_evidence_count: int = 0
    selected_evidence_count: int = 0
    rejected_security_count: int = 0
    repeated_chunk_ratio: float = 0.0
    reformulations_used: int = 0
    latency_ms: float = 0.0
    node_timings_ms: Dict[str, float] = Field(default_factory=dict)


class Agent12EvaluateResponse(BaseModel):
    """Canonical Agent 12 Output Contract consumed by ChatOrchestrator & Downstream Generation (Agent 13+)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    agent_id: str = "agent_12_evidence_evaluation_adaptive"
    evaluation_id: str
    request_id: str
    tenant_id: str
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None
    trace_id: str
    checkpoint_id: Optional[str] = None
    retrieval_round: int = 1
    status: AgentStatus
    decision: EvaluationDecision
    crag_label: CragLabel
    reflection_signals: SelfRagReflectionSignals
    sufficiency: SufficiencyBreakdown
    relevance: RelevanceEvaluationSummary
    coverage: CoverageEvaluationSummary
    redundancy: RedundancySummary
    contradictions: ContradictionSummary
    authority: AuthorityEvaluationSummary
    freshness: FreshnessEvaluationSummary
    adaptive_action: AdaptiveActionPlan
    abstention: AbstentionGuidance
    selected_evidence: List[SelectedEvidenceItem] = Field(default_factory=list)
    rejected_evidence_ids: List[str] = Field(default_factory=list)
    audit_trail: List[Dict[str, Any]] = Field(default_factory=list)
    metrics: EvaluationMetricsSummary = Field(default_factory=EvaluationMetricsSummary)
    policy_version: str = "v1.0.0"
