"""Pydantic v2 Transformation, HyDE, Follow-Up, Lineage & Validation schemas for Agent 7."""
from datetime import datetime, timezone
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    LifecycleStatus,
    TransformationMethod,
    TransformedQueryType,
)


class QueryValidationDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent_preserved: bool = True
    entities_preserved: bool = True
    constraints_preserved: bool = True
    semantic_similarity: float = Field(default=1.0, ge=0.0, le=1.0)
    semantic_drift_detected: bool = False
    passed: bool = True
    failure_reasons: List[str] = Field(default_factory=list)
    retries_attempted: int = 0


class TransformedQueryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    original_query_id: str
    parent_query_id: str
    query_text: str
    transformation_method: TransformationMethod
    query_type: TransformedQueryType
    retrieval_enabled: bool = True
    priority: int = Field(default=1, ge=1, le=20)
    dependencies: List[str] = Field(default_factory=list)
    expected_answer: str = ""
    validation_status: LifecycleStatus = LifecycleStatus.VALIDATED
    execution_status: LifecycleStatus = LifecycleStatus.SELECTED
    validation_detail: Optional[QueryValidationDetail] = None
    creation_timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    model_version: str = "deterministic"
    prompt_version: str = "v1.0.0"


class HyDEPassageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passage_id: str
    original_query_id: str
    parent_query_id: str
    hypothetical_text: str
    is_hypothetical: bool = True
    authoritative_evidence: bool = False
    domain: str = "GENERAL"
    embedding_model: str
    embedding_dimension: int
    embedding_vector: List[float] = Field(default_factory=list)
    embedding_computed: bool = False
    validation_status: LifecycleStatus = LifecycleStatus.VALIDATED


class QueryRelationshipEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parent_query_id: str
    child_query_id: str
    relationship: TransformationMethod
    dependency_only: bool = False


class FollowUpResolutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    was_follow_up: bool = False
    resolved_query: str
    resolved_references: Dict[str, str] = Field(default_factory=dict)
    active_topic: Optional[str] = None
    topic_shifted: bool = False
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
