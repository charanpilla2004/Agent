"""Canonical Agent 06 Pydantic v2 output response and error schemas."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    ConversationSignal,
    DatabaseRequirement,
    DomainClassification,
    IntentClassification,
    MultiDocumentRequirement,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    ComplexityResult,
    ConfidenceResult,
    DecisionStatus,
    ExecutionPlanSummary,
    KnowledgeBaseResolution,
    RetrievalStrategy,
    ToolResolution,
)


class ClassificationSummary(BaseModel):
    intent: str
    query_type: str
    domain: str
    subdomain: Optional[str] = None


class RequirementsSummary(BaseModel):
    document_retrieval: bool
    database_query: bool
    api_call: bool
    multiple_documents: bool


class QueryProcessingSummary(BaseModel):
    decomposition_required: bool
    rag_fusion_required: bool
    retrieval_strategy: RetrievalStrategy
    sub_queries: List[Dict[str, Any]] = Field(default_factory=list)
    generated_search_queries: List[Dict[str, Any]] = Field(default_factory=list)


class Agent6Response(BaseModel):
    """Complete Agent 06 structured execution plan output returned to Orchestrator."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    request_id: str
    trace_id: Optional[str] = None
    tenant_id: str
    user_id: str
    conversation_id: str
    session_id: str
    security_context: AuthenticatedContext
    classification: ClassificationSummary
    requirements: RequirementsSummary
    query_processing: QueryProcessingSummary
    execution_plan: ExecutionPlanSummary
    complexity: ComplexityResult
    confidence: ConfidenceResult
    decision_status: DecisionStatus
    fallback_reason: Optional[str] = None

    # Full modular sub-results for downstream agents & observability
    intent_details: IntentClassification
    query_type_details: QueryTypeClassification
    domain_details: DomainClassification
    retrieval_requirement_details: RetrievalRequirement
    database_requirement_details: DatabaseRequirement
    api_requirement_details: APIToolRequirement
    multi_document_details: MultiDocumentRequirement
    conversation_signal: ConversationSignal
    decomposition_result: QueryDecompositionResult
    rag_fusion_plan: RAGFusionPlan
    knowledge_base_resolution: KnowledgeBaseResolution
    tool_resolution: ToolResolution
    node_trace: List[str] = Field(default_factory=list)
    processing_duration_ms: float = 0.0


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    request_id: str = ""
    status: str = "ERROR"
    error: ErrorDetail
