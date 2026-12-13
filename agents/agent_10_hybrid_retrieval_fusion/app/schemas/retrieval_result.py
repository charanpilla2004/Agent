"""Canonical Retrieval Result Contract unifying Agent 08 (Dense) and Agent 09 (Sparse)."""
from enum import Enum
import math
from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class RetrieverType(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"


class RawRetrievalCandidate(BaseModel):
    """Normalized incoming candidate record preserving provenance, version & raw retrieval score."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str = Field(..., min_length=1, max_length=128)
    parent_chunk_id: Optional[str] = Field(default=None, max_length=128)
    document_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    knowledge_base_id: Optional[str] = Field(default=None, max_length=64)
    document_version: int = Field(default=1, ge=1)
    chunk_version: str = Field(default="v1", max_length=32)
    query_id: str = Field(..., min_length=1, max_length=128)
    subquestion_id: Optional[str] = Field(default=None, max_length=128)
    query_type: str = Field(default="original", max_length=64)
    query_weight: float = Field(default=1.0, ge=0.0, le=100.0)
    retriever: RetrieverType
    original_rank: int = Field(..., ge=1)
    original_score: float
    score_type: str = Field(default="similarity", max_length=32)  # cosine_similarity | bm25_raw
    retrieval_execution_id: str = Field(..., min_length=1, max_length=128)
    is_hyde: bool = False
    text: str = ""
    parent_text: Optional[str] = None
    source_metadata: Dict[str, Any] = Field(default_factory=dict)
    retriever_metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("chunk_id", "document_id", "tenant_id", "query_id", "retrieval_execution_id")
    @classmethod
    def check_clean_ids(cls, v: str) -> str:
        c = v.strip()
        if not c or "\x00" in c:
            raise ValueError("Identifier fields cannot be blank or contain null bytes.")
        return c

    @field_validator("original_score", "query_weight")
    @classmethod
    def check_finite_float(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("Retrieval scores and weights must be finite numbers (no NaN/Inf).")
        return float(v)
