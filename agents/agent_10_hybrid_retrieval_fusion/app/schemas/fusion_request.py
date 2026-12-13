"""Standardized Hybrid Fusion Request Schema for Agent 10."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import FusionRuntimeConfig
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.query_context import (
    FusionExecutionContext,
    QueryVariantInfo,
    RetrieverExecutionEnvelope,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import RawRetrievalCandidate


class HybridFusionRequest(BaseModel):
    """Canonical Agent 10 request accepting normalized Dense (A08) & Sparse (A09) candidate lists."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    knowledge_base_ids: List[str] = Field(default_factory=list)
    original_query: str = Field(..., min_length=1, max_length=8000)
    query_variants: List[QueryVariantInfo] = Field(default_factory=list)
    dense_results: List[RawRetrievalCandidate] = Field(default_factory=list)
    sparse_results: List[RawRetrievalCandidate] = Field(default_factory=list)
    dense_execution: Optional[RetrieverExecutionEnvelope] = None
    sparse_execution: Optional[RetrieverExecutionEnvelope] = None
    fusion_config: FusionRuntimeConfig = Field(default_factory=FusionRuntimeConfig)
    execution_context: FusionExecutionContext = Field(default_factory=FusionExecutionContext)
    # Optional direct upstream envelopes when routed internally
    upstream_dense_payload: Optional[Dict[str, Any]] = None
    upstream_sparse_payload: Optional[Dict[str, Any]] = None

    @field_validator("request_id", "tenant_id", "original_query")
    @classmethod
    def check_clean(cls, v: str) -> str:
        c = v.strip()
        if not c or "\x00" in c:
            raise ValueError("request_id, tenant_id, and original_query must not be blank.")
        return c
