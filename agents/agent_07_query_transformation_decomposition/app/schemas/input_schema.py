"""Strict Pydantic v2 input schemas for Agent 7 (never alters original_query)."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.agent_07_query_transformation_decomposition.app.core.config import settings
from agents.agent_07_query_transformation_decomposition.app.core.constants import (
    SUPPORTED_RETRIEVAL_MODES,
)


class ConversationMessageItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = Field(..., min_length=1, max_length=32)
    content: str = Field(..., min_length=1, max_length=4000)
    timestamp: Optional[str] = None
    topic: Optional[str] = None


class ConversationContextInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    active_topic: Optional[str] = Field(default=None, max_length=256)
    summary: Optional[str] = Field(default=None, max_length=2000)
    relevant_messages: List[ConversationMessageItem] = Field(default_factory=list)


class ClassificationMetadataInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    intent: str = Field(default="information_retrieval", max_length=64)
    query_type: str = Field(default="document_query", max_length=64)
    domain: str = Field(default="GENERAL", max_length=64)
    subdomain: Optional[str] = Field(default=None, max_length=64)
    complexity: str = Field(default="simple", max_length=32)
    ambiguity: str = Field(default="low", max_length=32)
    decomposition_required: bool = False
    rag_fusion_required: bool = False
    multi_hop_required: Optional[bool] = None
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    sub_queries_hint: List[str] = Field(default_factory=list)
    fusion_queries_hint: List[str] = Field(default_factory=list)


class RetrievalPreferencesInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: str = Field(default="Hybrid")
    top_k: int = Field(default=10, ge=1, le=100)
    hyde_eligible: bool = True
    knowledge_base_ids: List[str] = Field(default_factory=list)
    authorized_document_ids: List[str] = Field(default_factory=list)

    @field_validator("mode")
    @classmethod
    def validate_retrieval_mode(cls, value: str) -> str:
        norm = value.strip().title()
        if norm not in SUPPORTED_RETRIEVAL_MODES:
            raise ValueError(
                f"Unsupported retrieval mode '{value}'. Must be one of {sorted(SUPPORTED_RETRIEVAL_MODES)}."
            )
        return norm


class TransformationConfigInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    max_generated_queries: int = Field(default=settings.AGENT_7_MAX_QUERIES, ge=1, le=20)
    max_subquestions: int = Field(default=settings.AGENT_7_MAX_SUBQUESTIONS, ge=1, le=20)
    max_hyde_passages: int = Field(default=settings.AGENT_7_MAX_HYDE_PASSAGES, ge=0, le=5)
    max_retries: int = Field(default=settings.AGENT_7_MAX_RETRIES, ge=0, le=3)
    max_hops: int = Field(default=settings.AGENT_7_MAX_HOPS, ge=1, le=10)
    enable_rewriting: bool = settings.AGENT_7_ENABLE_QUERY_REWRITING
    enable_expansion: bool = settings.AGENT_7_ENABLE_QUERY_EXPANSION
    enable_multi_query: bool = settings.AGENT_7_ENABLE_MULTI_QUERY
    enable_hyde: bool = settings.AGENT_7_ENABLE_HYDE
    enable_decomposition: bool = settings.AGENT_7_ENABLE_DECOMPOSITION
    enable_multi_hop: bool = settings.AGENT_7_ENABLE_MULTI_HOP


class Agent7TransformRequest(BaseModel):
    """Canonical upstream input schema accepted by Agent 7."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str = Field(..., min_length=1, max_length=64)
    user_id: str = Field(..., min_length=1, max_length=64)
    conversation_id: str = Field(..., min_length=1, max_length=64)
    original_query: str = Field(..., min_length=1, max_length=settings.MAX_QUERY_CHARS)
    conversation_context: ConversationContextInput = Field(default_factory=ConversationContextInput)
    classification_metadata: ClassificationMetadataInput = Field(default_factory=ClassificationMetadataInput)
    retrieval_preferences: RetrievalPreferencesInput = Field(default_factory=RetrievalPreferencesInput)
    transformation_config: TransformationConfigInput = Field(default_factory=TransformationConfigInput)
    user_roles: List[str] = Field(default_factory=lambda: ["user"])
    group_ids: List[str] = Field(default_factory=list)
    trace_id: Optional[str] = Field(default=None, max_length=128)
    custom_entity_patterns: Dict[str, str] = Field(default_factory=dict)

    @field_validator("request_id", "tenant_id", "user_id", "conversation_id")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or "\x00" in cleaned:
            raise ValueError("Identifier cannot be blank or contain null bytes.")
        return cleaned

    @field_validator("original_query")
    @classmethod
    def validate_query_not_blank(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Query cannot contain null bytes.")
        if not value.strip():
            raise ValueError("original_query cannot be empty or whitespace-only.")
        # Preserve original_query verbatim without rewriting or trimming internal spacing
        return value
