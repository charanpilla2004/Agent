"""Query Variant & Execution Envelope Contracts for Agent 10."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class QueryVariantInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query_id: str = Field(..., min_length=1, max_length=128)
    parent_query_id: Optional[str] = None
    original_query_id: Optional[str] = None
    subquestion_id: Optional[str] = None
    query_text: str = Field(..., min_length=1)
    query_type: str = "original"
    weight: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    is_hyde: bool = False


class RetrieverExecutionEnvelope(BaseModel):
    """Captures status, execution_id, timestamp & errors of Agent 08 Dense or Agent 09 Sparse."""

    model_config = ConfigDict(extra="ignore")

    retriever: str  # dense | sparse
    execution_id: str = Field(..., min_length=1, max_length=128)
    status: str = "SUCCESS"  # SUCCESS | PARTIAL_SUCCESS | NO_RESULTS | FAILED | TIMEOUT
    timed_out: bool = False
    error_message: Optional[str] = None
    timestamp_utc: Optional[str] = None
    raw_count: int = 0


class FusionExecutionContext(BaseModel):
    model_config = ConfigDict(extra="ignore")

    trace_id: Optional[str] = None
    user_id: Optional[str] = None
    user_roles: tuple[str, ...] = ("user",)
    conversation_id: Optional[str] = None
    enforce_tenant_isolation: bool = True
    allow_partial_results: Optional[bool] = None
    timestamp_utc: Optional[str] = None
    authorized_knowledge_base_ids: tuple[str, ...] = ()
    authorized_document_ids: tuple[str, ...] = ()
