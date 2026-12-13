"""Pydantic v2 classification and requirement detection schemas for Agent 06."""
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class IntentType(str, Enum):
    INFORMATION_RETRIEVAL = "INFORMATION_RETRIEVAL"
    SUMMARIZATION = "SUMMARIZATION"
    COMPARISON = "COMPARISON"
    STRUCTURED_DATA_QUERY = "STRUCTURED_DATA_QUERY"
    AGGREGATION = "AGGREGATION"
    REPORT_GENERATION = "REPORT_GENERATION"
    CONVERSATION = "CONVERSATION"
    GREETING = "GREETING"
    FOLLOW_UP = "FOLLOW_UP"
    ACTION_REQUEST = "ACTION_REQUEST"
    UNKNOWN = "UNKNOWN"


class QueryType(str, Enum):
    DOCUMENT_QUERY = "DOCUMENT_QUERY"
    DATABASE_QUERY = "DATABASE_QUERY"
    API_QUERY = "API_QUERY"
    CONVERSATIONAL_QUERY = "CONVERSATIONAL_QUERY"
    MULTI_DOCUMENT_QUERY = "MULTI_DOCUMENT_QUERY"
    HYBRID_QUERY = "HYBRID_QUERY"
    ANALYTICAL_QUERY = "ANALYTICAL_QUERY"
    ACTION_QUERY = "ACTION_QUERY"
    UNKNOWN_QUERY = "UNKNOWN_QUERY"


class BusinessDomain(str, Enum):
    HR = "HR"
    FINANCE = "FINANCE"
    SALES = "SALES"
    MARKETING = "MARKETING"
    TECHNOLOGY = "TECHNOLOGY"
    OPERATIONS = "OPERATIONS"
    LEGAL = "LEGAL"
    COMPLIANCE = "COMPLIANCE"
    PROCUREMENT = "PROCUREMENT"
    CUSTOMER_SUPPORT = "CUSTOMER_SUPPORT"
    GENERAL = "GENERAL"
    UNKNOWN = "UNKNOWN"


class ClassificationMethod(str, Enum):
    RULE_BASED = "RULE_BASED"
    LLM_SEMANTIC = "LLM_SEMANTIC"
    EMBEDDING_SIMILARITY = "EMBEDDING_SIMILARITY"
    METADATA_REGISTRY = "METADATA_REGISTRY"
    CONVERSATION_CONTEXT = "CONVERSATION_CONTEXT"
    HYBRID = "HYBRID"
    FALLBACK = "FALLBACK"


class SQLOperation(str, Enum):
    SELECT = "SELECT"
    COUNT = "COUNT"
    SUM = "SUM"
    AVG = "AVG"
    MIN = "MIN"
    MAX = "MAX"
    GROUP_BY = "GROUP_BY"
    ORDER_BY = "ORDER_BY"
    FILTER = "FILTER"
    JOIN = "JOIN"


class IntentClassification(BaseModel):
    """Module 1 output: Classified user intent with provenance and confidence."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentType
    secondary_intents: List[IntentType] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    method: ClassificationMethod
    reason: str = ""
    signals: List[str] = Field(default_factory=list)


class QueryTypeClassification(BaseModel):
    """Module 2 output: Execution-oriented query type classification."""

    model_config = ConfigDict(extra="forbid")

    query_type: QueryType
    requires_vector_retrieval: bool = False
    requires_sql_access: bool = False
    requires_api_access: bool = False
    requires_multi_workflow: bool = False
    conversation_only: bool = False
    confidence: float = Field(..., ge=0.0, le=1.0)
    method: ClassificationMethod
    reason: str = ""


class DomainAlternative(BaseModel):
    domain: str
    subdomain: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0)


class DomainClassification(BaseModel):
    """Module 3 output: Domain & subdomain classification with alternatives."""

    model_config = ConfigDict(extra="forbid")

    domain: BusinessDomain
    subdomain: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    classification_method: ClassificationMethod
    alternative_domains: List[DomainAlternative] = Field(default_factory=list)
    registry_verified: bool = False


class RetrievalRequirement(BaseModel):
    """Module 4 output: Whether tenant-uploaded document retrieval is needed."""

    model_config = ConfigDict(extra="forbid")

    requires_document_retrieval: bool
    reason: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    tenant_specific_entities: List[str] = Field(default_factory=list)
    method: ClassificationMethod = ClassificationMethod.HYBRID


class DatabaseRequirement(BaseModel):
    """Module 5 output: Structured SQL/database extraction without executing SQL."""

    model_config = ConfigDict(extra="forbid")

    requires_database_query: bool = False
    entity: Optional[str] = None
    operations: List[SQLOperation] = Field(default_factory=list)
    filters: Dict[str, Any] = Field(default_factory=dict)
    date_ranges: List[str] = Field(default_factory=list)
    aggregations: List[str] = Field(default_factory=list)
    group_by: List[str] = Field(default_factory=list)
    order_by: Optional[str] = None
    limit: Optional[int] = Field(default=None, ge=1, le=1000)
    required_tool_hint: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class APIToolRequirement(BaseModel):
    """Live API / external action requirement detection (validated downstream)."""

    model_config = ConfigDict(extra="forbid")

    requires_api_call: bool = False
    action_type: Optional[str] = None
    target_service: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class MultiDocumentRequirement(BaseModel):
    """Module 6 output: Multi-document & cross-version synthesis planning."""

    model_config = ConfigDict(extra="forbid")

    requires_multiple_documents: bool = False
    estimated_document_scope: int = Field(default=1, ge=0)
    scope_type: str = "single"  # none | single | multi_version | multi_document | cross_domain
    target_domains: List[str] = Field(default_factory=list)
    date_or_version_markers: List[str] = Field(default_factory=list)
    document_types: List[str] = Field(default_factory=list)
    requires_parallel_retrieval: bool = False
    requires_evidence_aggregation: bool = False
    requires_source_attribution: bool = True
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class ConversationSignal(BaseModel):
    """Module 7 output: Greeting, chit-chat, and follow-up reconstruction."""

    model_config = ConfigDict(extra="forbid")

    is_greeting: bool = False
    is_conversational_only: bool = False
    is_follow_up: bool = False
    category: str = "NONE"  # NONE | GREETING | THANK_YOU | GOODBYE | CHITCHAT | FOLLOW_UP
    reconstructed_query: Optional[str] = None
    inherited_domain: Optional[str] = None
    inherited_intent: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
