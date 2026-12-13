"""Pydantic v2 query decomposition schemas for Agent 06."""
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SubQuerySourceType(str, Enum):
    DOCUMENT = "DOCUMENT"
    MULTI_DOCUMENT = "MULTI_DOCUMENT"
    DATABASE = "DATABASE"
    API = "API"
    HYBRID = "HYBRID"


class SubQuery(BaseModel):
    """Single atomic, independently schedulable sub-query with explicit DAG dependencies."""

    model_config = ConfigDict(extra="forbid")

    sub_query_id: str = Field(..., min_length=1, max_length=64)
    original_query_id: str = Field(..., min_length=1, max_length=128)
    sub_query: str = Field(..., min_length=2, max_length=2000)
    intent: str = Field(default="INFORMATION_RETRIEVAL", max_length=64)
    domain: str = Field(default="GENERAL", max_length=64)
    subdomain: Optional[str] = Field(default=None, max_length=64)
    expected_information: str = Field(default="", max_length=1000)
    required_source_type: SubQuerySourceType = SubQuerySourceType.DOCUMENT
    knowledge_base_candidates: List[str] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)
    execution_priority: int = Field(default=1, ge=1, le=20)
    depth: int = Field(default=1, ge=1, le=5)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)


class QueryDecompositionResult(BaseModel):
    """Module 11 output: Validated sub-query DAG & execution waves."""

    model_config = ConfigDict(extra="forbid")

    decomposition_required: bool = False
    method: str = "NONE"  # NONE | RULE_BASED | LLM_SEMANTIC | HYBRID | RECURSIVE
    reason: str = ""
    sub_queries: List[SubQuery] = Field(default_factory=list)
    execution_waves: List[List[str]] = Field(default_factory=list)
    validation_passed: bool = True
    validation_errors: List[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    fallback_applied: bool = False

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "QueryDecompositionResult":
        seen = set()
        for sq in self.sub_queries:
            if sq.sub_query_id in seen:
                raise ValueError(f"Duplicate sub_query_id '{sq.sub_query_id}' in decomposition result.")
            seen.add(sq.sub_query_id)
        return self
