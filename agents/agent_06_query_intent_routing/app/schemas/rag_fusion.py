"""Pydantic v2 RAG-Fusion query generation and parallel retrieval planning schemas."""
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class GeneratedSearchQuery(BaseModel):
    """Alternative search query generated for RAG-Fusion multi-query retrieval."""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(..., min_length=1, max_length=64)
    target_sub_query_id: Optional[str] = Field(default=None, max_length=64)
    query_text: str = Field(..., min_length=2, max_length=2000)
    is_original: bool = False
    generation_method: str = "LLM_PARAPHRASE"  # ORIGINAL | LLM_PARAPHRASE | SYNONYM_EXPANSION | ACRONYM_EXPANSION | RULE_REFORMULATION
    preserved_entities: List[str] = Field(default_factory=list)
    preserved_dates: List[str] = Field(default_factory=list)
    domain: str = "GENERAL"
    tenant_id: str = Field(..., min_length=1, max_length=64)


class RAGFusionPlan(BaseModel):
    """Module 12 output: Retrieval plan consumed downstream by retrieval & RRF ranker."""

    model_config = ConfigDict(extra="forbid")

    rag_fusion_required: bool = False
    eligibility_reason: str = ""
    original_query_included: bool = True
    generated_search_queries: List[GeneratedSearchQuery] = Field(default_factory=list)
    rrf_enabled: bool = False
    rrf_k: int = Field(default=60, ge=1, le=500)
    per_query_top_k: int = Field(default=10, ge=1, le=100)
    final_top_k: int = Field(default=10, ge=1, le=100)
    deduplicate_chunks: bool = True
    compatible_retrievers: List[str] = Field(default_factory=lambda: ["dense", "sparse_bm25"])
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    fallback_applied: bool = False
