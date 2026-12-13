"""Internal Filter AST, Collection, Search Strategy & Embedding Config Schemas."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class MatchValueCondition(BaseModel):
    value: Any


class MatchAnyCondition(BaseModel):
    any: List[Any]


class MatchExceptCondition(BaseModel):
    except_values: List[Any]


class RangeCondition(BaseModel):
    gte: Optional[float | str] = None
    lte: Optional[float | str] = None
    gt: Optional[float | str] = None
    lt: Optional[float | str] = None


class FieldFilterClause(BaseModel):
    key: str
    match: Optional[MatchValueCondition | MatchAnyCondition | MatchExceptCondition] = None
    range: Optional[RangeCondition] = None


class VectorFilterSpec(BaseModel):
    """Vendor-neutral Qdrant-compatible Filter AST compiled cleanly to ChromaDB or Qdrant."""

    model_config = ConfigDict(extra="forbid")

    must: List[FieldFilterClause] = Field(default_factory=list)
    should: List[FieldFilterClause] = Field(default_factory=list)
    must_not: List[FieldFilterClause] = Field(default_factory=list)


class EmbeddingModelConfig(BaseModel):
    model_id: str
    model_name: str
    model_version: str
    dimensions: int
    distance_metric: str = "Cosine"
    provider: str = "huggingface_local"
    query_instruction: str = ""
    collection_name: str
    vector_name: Optional[str] = None
    status: str = "ACTIVE"


class CollectionInfo(BaseModel):
    collection_name: str
    backend: str
    exists: bool
    dimensions: Optional[int] = None
    distance_metric: str = "cosine"
    record_count: int = 0
    is_active: bool = True


class SearchStrategyConfig(BaseModel):
    distance_metric: str = "Cosine"
    search_mode: str = "approximate"
    hnsw_ef: int = 100
    top_k: int = 10
    overfetch_top_k: int = 15
    vector_name: Optional[str] = None
    timeout_seconds: float = 5.0
    include_payload: bool = True
    include_vectors: bool = False
