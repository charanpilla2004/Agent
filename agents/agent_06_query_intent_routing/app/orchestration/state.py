"""LangGraph Workflow State Schema for Agent 06."""
from typing import Any, Dict, List, Optional, TypedDict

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
from agents.agent_06_query_intent_routing.app.schemas.request import (
    Agent6Request,
    AuthenticatedContext,
    ConversationTurn,
)
from agents.agent_06_query_intent_routing.app.schemas.response import Agent6Response
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    ComplexityResult,
    ConfidenceResult,
    KnowledgeBaseResolution,
    RetrievalStrategy,
    RoutingDecision,
    ToolResolution,
)


class Agent6GraphState(TypedDict, total=False):
    """Typed state flowing across the conditional Agent 06 routing graph."""

    request: Agent6Request
    security_context: AuthenticatedContext
    history: List[ConversationTurn]
    effective_query: str

    conversation_signal: ConversationSignal
    intent_details: IntentClassification
    domain_details: DomainClassification
    retrieval_requirement_details: RetrievalRequirement
    database_requirement_details: DatabaseRequirement
    api_requirement_details: APIToolRequirement
    multi_document_details: MultiDocumentRequirement
    query_type_details: QueryTypeClassification

    complexity: ComplexityResult
    should_decompose: bool
    decomposition_reason: str
    decomposition_result: QueryDecompositionResult

    should_rag_fusion: bool
    fusion_reason: str
    rag_fusion_plan: RAGFusionPlan

    knowledge_base_resolution: KnowledgeBaseResolution
    tool_resolution: ToolResolution
    retrieval_strategy: RetrievalStrategy
    confidence: ConfidenceResult
    routing_decision: RoutingDecision

    node_trace: List[str]
    started_at_perf: float
    response: Agent6Response
