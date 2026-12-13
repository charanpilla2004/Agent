"""Canonical Pydantic v2 output schema for Agent 7."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    ExtractedEntityItem,
    KeywordExtractionResult,
    QueryAnalysisBundle,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_plan_schema import (
    ExecutionPlanContract,
    PreservedConstraints,
    QueryBudgetReport,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    FollowUpResolutionResult,
    HyDEPassageRecord,
    QueryRelationshipEdge,
    TransformedQueryRecord,
)


class Agent7Response(BaseModel):
    """Structured execution plan emitted by Agent 7 for downstream retrieval/fusion agents."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    agent_name: str = "Agent 7"
    request_id: str
    tenant_id: str
    user_id: str
    conversation_id: str
    original_query: str
    resolved_query: str
    followup_resolution: FollowUpResolutionResult
    query_analysis: QueryAnalysisBundle
    entities: List[ExtractedEntityItem] = Field(default_factory=list)
    keywords: KeywordExtractionResult
    execution_plan: ExecutionPlanContract
    queries: List[TransformedQueryRecord] = Field(default_factory=list)
    hyde_passages: List[HyDEPassageRecord] = Field(default_factory=list)
    query_relationships: List[QueryRelationshipEdge] = Field(default_factory=list)
    dependencies: Dict[str, List[str]] = Field(default_factory=dict)
    constraints: PreservedConstraints
    budget: QueryBudgetReport
    status: str = "COMPLETED"  # COMPLETED | FALLBACK | NEEDS_CLARIFICATION | FAILED
    errors: List[str] = Field(default_factory=list)
    processing_metadata: Dict[str, Any] = Field(default_factory=dict)


class Agent7RequestHistoryResponse(BaseModel):
    """Authorized transformation status & lineage view returned by GET /api/v1/agent-7/requests/{request_id}."""

    request_id: str
    tenant_id: str
    conversation_id: str
    status: str
    primary_intent: Optional[str] = None
    complexity_level: Optional[str] = None
    query_count: int = 0
    budget_summary: Dict[str, Any] = Field(default_factory=dict)
    lineage: List[Dict[str, Any]] = Field(default_factory=list)
    processing_duration_ms: float = 0.0
    created_at: Optional[str] = None
