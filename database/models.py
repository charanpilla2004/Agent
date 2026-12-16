"""Database models defining schemas for Documents, Pages, Elements, Jobs, Users, and Artifacts."""
from datetime import datetime, timezone
from typing import Any
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, relationship
from sqlalchemy.types import JSON

from shared.common.constants import DocumentStatus, PipelineType, ProcessingStage

JSON_TYPE = JSON().with_variant(JSONB, "postgresql")


class Base(DeclarativeBase):
    """Declarative Base for all RAG database models."""
    pass


class DocumentModel(Base):
    """Document metadata and status catalog."""
    __tablename__ = "documents"

    id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    version = Column(Integer, default=1, nullable=False)
    file_name = Column(String(255), nullable=False)
    file_hash = Column(String(64), nullable=False, index=True)
    mime_type = Column(String(100), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    status = Column(String(32), default=DocumentStatus.RECEIVED.value, nullable=False, index=True)
    pipeline_type = Column(String(32), nullable=True)
    total_pages = Column(Integer, default=0, nullable=False)
    raw_storage_path = Column(Text, nullable=False)
    manifest_storage_path = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    custom_metadata = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    pages = relationship("PageModel", back_populates="document", cascade="all, delete-orphan")
    elements = relationship("ElementModel", back_populates="document", cascade="all, delete-orphan")
    jobs = relationship("JobModel", back_populates="document", cascade="all, delete-orphan")
    chunks = relationship("ChunkModel", back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (
        Index("idx_doc_tenant_hash", "tenant_id", "file_hash"),
        Index("idx_doc_tenant_status", "tenant_id", "status"),
    )


class PageModel(Base):
    """Individual page extraction metadata."""
    __tablename__ = "document_pages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number = Column(Integer, nullable=False)
    classification = Column(String(32), nullable=False)
    width = Column(Float, default=0.0)
    height = Column(Float, default=0.0)
    rotation = Column(Integer, default=0)
    text_content = Column(Text, default="")
    has_tables = Column(Boolean, default=False)
    has_images = Column(Boolean, default=False)
    has_ocr = Column(Boolean, default=False)
    ocr_confidence = Column(Float, nullable=True)
    properties = Column(JSON_TYPE, default=dict)

    document = relationship("DocumentModel", back_populates="pages")

    __table_args__ = (
        Index("idx_page_doc_num", "document_id", "page_number", unique=True),
    )


class ElementModel(Base):
    """Normalized content element."""
    __tablename__ = "document_elements"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number = Column(Integer, nullable=False)
    element_id = Column(String(64), nullable=False, index=True)
    element_type = Column(String(32), nullable=False)
    reading_order_index = Column(Integer, nullable=False)
    text = Column(Text, default="", nullable=False)
    raw_text = Column(Text, nullable=True)
    bounding_box = Column(JSON_TYPE, nullable=True)
    confidence = Column(Float, default=1.0)
    parent_element_id = Column(String(64), nullable=True)
    level = Column(Integer, default=0)
    properties = Column(JSON_TYPE, default=dict)

    document = relationship("DocumentModel", back_populates="elements")

    __table_args__ = (
        Index("idx_elem_doc_order", "document_id", "reading_order_index"),
    )


class JobModel(Base):
    """Background processing task record."""
    __tablename__ = "processing_jobs"

    id = Column(String(64), primary_key=True, index=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    status = Column(String(32), default=DocumentStatus.RECEIVED.value, nullable=False)
    stage = Column(String(32), default=ProcessingStage.INGESTION.value, nullable=False)
    progress_percentage = Column(Float, default=0.0, nullable=False)
    current_step = Column(String(255), default="")
    error_message = Column(Text, nullable=True)
    execution_logs = Column(JSON_TYPE, default=list)
    step_telemetry = Column(JSON_TYPE, default=dict)
    error_details = Column(JSON_TYPE, default=dict)
    downstream_event = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    document = relationship("DocumentModel", back_populates="jobs")


class BusinessTenantModel(Base):
    """Registered company/business workspace enforcing strict tenant membership."""
    __tablename__ = "business_tenants"

    tenant_id = Column(String(64), primary_key=True, index=True)
    company_name = Column(String(255), nullable=False)
    invite_code = Column(String(64), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class UserModel(Base):
    """User account entity for multi-tenant authentication and access control."""
    __tablename__ = "users"

    id = Column(String(64), primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(255), nullable=True)
    hashed_password = Column(String(255), nullable=False)
    tenant_id = Column(String(64), default="default_tenant", nullable=False, index=True)
    role = Column(String(32), default="editor", nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    last_login = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("idx_user_tenant", "tenant_id", "username"),
    )


class ChunkModel(Base):
    """Intelligent chunk entity produced by Agent 03 with parent-child hierarchy."""
    __tablename__ = "document_chunks"

    id = Column(String(64), primary_key=True, index=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), default="default_tenant", nullable=False, index=True)
    parent_chunk_id = Column(String(64), nullable=True, index=True)
    chunk_type = Column(String(32), default="standard", nullable=False)  # parent, child, table, code, semantic
    chunk_index = Column(Integer, default=0, nullable=False)
    content = Column(Text, nullable=False)
    contextualized_content = Column(Text, nullable=True)
    token_count = Column(Integer, default=0, nullable=False)
    char_count = Column(Integer, default=0, nullable=False)
    page_number = Column(Integer, default=1, nullable=False)
    section_path = Column(String(255), nullable=True)
    content_hash = Column(String(64), nullable=False, index=True)
    strategy_used = Column(String(64), default="recursive", nullable=False)
    custom_metadata = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    document = relationship("DocumentModel", back_populates="chunks")

    __table_args__ = (
        Index("idx_chunk_doc_tenant", "document_id", "tenant_id"),
        Index("idx_chunk_parent", "parent_chunk_id"),
        Index("idx_chunk_hash", "content_hash"),
    )


class IndexJobModel(Base):
    """Indexing job tracking table for Agent 04 vector indexing lifecycle."""
    __tablename__ = "index_jobs"

    job_id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    document_id = Column(String(64), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    document_version = Column(Integer, default=1, nullable=False)
    index_version = Column(String(32), default="v1", nullable=False)
    status = Column(String(32), default="QUEUED", nullable=False, index=True)
    total_chunks = Column(Integer, default=0, nullable=False)
    processed_chunks = Column(Integer, default=0, nullable=False)
    failed_chunks = Column(Integer, default=0, nullable=False)
    collection_name = Column(String(128), default="rag_chunks_bge_small_v1", nullable=False)
    model_name = Column(String(128), default="BAAI/bge-small-en-v1.5", nullable=False)
    dimension = Column(Integer, default=384, nullable=False)
    error_message = Column(Text, nullable=True)
    custom_metadata = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_index_job_tenant_doc", "tenant_id", "document_id"),
        Index("idx_index_job_status", "status"),
    )


class VectorPointModel(Base):
    """Vector points table for local/embedded vector store persistence."""
    __tablename__ = "vector_points"

    point_id = Column(String(64), primary_key=True, index=True)
    collection_name = Column(String(128), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    document_id = Column(String(64), nullable=False, index=True)
    document_version = Column(Integer, default=1, nullable=False)
    index_version = Column(String(32), default="v1", nullable=False)
    chunk_id = Column(String(64), nullable=False, index=True)
    dense_vector = Column(JSON_TYPE, nullable=False)  # JSON-serialized list of floats
    payload = Column(JSON_TYPE, default=dict)
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("idx_vector_coll_tenant", "collection_name", "tenant_id"),
        Index("idx_vector_doc_version", "document_id", "document_version", "is_active"),
        Index("idx_vector_chunk", "chunk_id"),
    )


class ConversationModel(Base):
    """Multi-tenant conversation entity with user ownership and role/group access rules."""
    __tablename__ = "conversations"

    id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=True)
    allowed_roles = Column(JSON_TYPE, default=list)
    allowed_group_ids = Column(JSON_TYPE, default=list)
    status = Column(String(32), default="active", nullable=False, index=True)  # active, closed, archived
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    custom_metadata = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_conv_tenant_user", "tenant_id", "user_id"),
        Index("idx_conv_tenant_active", "tenant_id", "is_active"),
    )


class UserSessionModel(Base):
    """Server-side user session associated with a tenant, user, and optional conversation."""
    __tablename__ = "user_sessions"

    id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    conversation_id = Column(String(64), ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True, index=True)
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    is_revoked = Column(Boolean, default=False, nullable=False, index=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    last_seen_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("idx_sess_tenant_user", "tenant_id", "user_id"),
        Index("idx_sess_conv", "conversation_id"),
    )


class ChatMessageModel(Base):
    """Persisted turn-by-turn conversation messages & citations scoped to (tenant_id, user_id, conversation_id)."""
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(String(64), unique=True, nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    conversation_id = Column(String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    session_id = Column(String(64), nullable=False, index=True)
    request_id = Column(String(64), nullable=True, index=True)
    role = Column(String(16), nullable=False)  # 'user' | 'assistant' | 'system'
    content = Column(Text, nullable=False)
    citations = Column(JSON_TYPE, default=list)
    trace = Column(JSON_TYPE, default=list)
    message_metadata = Column("metadata", JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("idx_chat_msg_conv", "tenant_id", "user_id", "conversation_id"),
        Index("idx_chat_msg_conv_created", "tenant_id", "user_id", "conversation_id", "created_at"),
    )


class ConversationSummaryModel(Base):
    """Rolling factual summaries of older message ranges scoped strictly to (tenant_id, user_id, conversation_id)."""
    __tablename__ = "conversation_summaries"

    summary_id = Column(String(64), primary_key=True, index=True)
    conversation_id = Column(String(64), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    summary = Column(Text, nullable=False)
    message_start_id = Column(String(64), nullable=False)
    message_end_id = Column(String(64), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_conv_sum_scope", "tenant_id", "user_id", "conversation_id"),
        UniqueConstraint("conversation_id", "message_start_id", "message_end_id", name="uq_conv_sum_range"),
    )


class LangGraphCheckpointModel(Base):
    """Durable workflow checkpoints keyed by thread_id=conversation_id and scoped to (tenant_id, user_id)."""
    __tablename__ = "langgraph_checkpoints"

    checkpoint_id = Column(String(64), primary_key=True, index=True)
    thread_id = Column(String(64), nullable=False, index=True)
    parent_checkpoint_id = Column(String(64), nullable=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    request_id = Column(String(64), nullable=True, index=True)
    stage = Column(String(64), nullable=False, default="initialized")
    status = Column(String(32), nullable=False, default="active", index=True)
    next_nodes = Column(JSON_TYPE, default=list)
    state_snapshot = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_lg_ckpt_thread_scope", "tenant_id", "user_id", "thread_id", "created_at"),
    )


class ChatRequestModel(Base):
    """Durable audit and metadata log for Agent 05 query intake and validation."""
    __tablename__ = "chat_requests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(64), unique=True, nullable=False, index=True)
    trace_id = Column(String(64), nullable=False, index=True)
    correlation_id = Column(String(64), nullable=True, index=True)
    idempotency_key = Column(String(128), nullable=True, index=True)
    idempotency_payload_hash = Column(String(64), nullable=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    conversation_id = Column(String(64), nullable=False, index=True)
    session_id = Column(String(64), nullable=False, index=True)
    original_query = Column(Text, nullable=True)
    normalized_query = Column(Text, nullable=True)
    language = Column(String(16), nullable=True)
    language_confidence = Column(Float, nullable=True)
    language_status = Column(String(32), nullable=True)
    query_char_length = Column(Integer, default=0, nullable=False)
    query_token_count = Column(Integer, default=0, nullable=False)
    status = Column(String(32), nullable=False, index=True)  # VALIDATED, REJECTED, DISPATCH_FAILED
    error_code = Column(String(64), nullable=True, index=True)
    api_version = Column(String(32), default="v1", nullable=False)
    agent_version = Column(String(32), default="1.0.0", nullable=False)
    processing_duration_ms = Column(Float, default=0.0, nullable=False)
    received_at = Column(DateTime(timezone=True), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("idx_chat_req_tenant_user", "tenant_id", "user_id"),
        Index("idx_chat_req_conv_sess", "conversation_id", "session_id"),
        Index("idx_chat_req_idem", "tenant_id", "user_id", "idempotency_key"),
    )


class DocumentMetadataRegistryModel(Base):
    """Synchronized Document & Knowledge Base Metadata Registry linking Agents 1-4 to Agent 6."""
    __tablename__ = "document_metadata_registry"

    document_id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    knowledge_base_id = Column(String(64), nullable=False, index=True)
    domain = Column(String(64), default="GENERAL", nullable=False, index=True)
    subdomain = Column(String(64), default="OVERVIEW", nullable=False, index=True)
    document_type = Column(String(64), default="GENERAL", nullable=False)
    processing_status = Column(String(32), default="INDEXED", nullable=False, index=True)
    vector_collection = Column(String(128), default="rag_chunks_bge_small_v1", nullable=False)
    version = Column(Integer, default=1, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    sensitivity_level = Column(String(32), default="public", nullable=False, index=True)
    allowed_roles = Column(JSON_TYPE, default=list)
    allowed_group_ids = Column(JSON_TYPE, default=list)
    title = Column(String(255), nullable=True)
    file_name = Column(String(255), nullable=True)
    chunk_count = Column(Integer, default=0, nullable=False)
    custom_metadata = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_dmr_tenant_domain", "tenant_id", "domain", "subdomain"),
        Index("idx_dmr_tenant_status", "tenant_id", "processing_status", "is_active"),
        Index("idx_dmr_kb", "tenant_id", "knowledge_base_id"),
    )


class Agent6AuditLogModel(Base):
    """Privacy-preserving routing & planning audit trail for Agent 06."""
    __tablename__ = "agent_06_audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    request_id = Column(String(64), nullable=False, index=True)
    trace_id = Column(String(64), nullable=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_identifier_hash = Column(String(64), nullable=False, index=True)
    conversation_id = Column(String(64), nullable=True, index=True)
    intent = Column(String(64), nullable=False)
    query_type = Column(String(64), nullable=False)
    domain = Column(String(64), nullable=False)
    subdomain = Column(String(64), nullable=True)
    complexity_level = Column(String(32), nullable=False)
    complexity_score = Column(Float, default=0.0, nullable=False)
    decomposition_required = Column(Boolean, default=False, nullable=False)
    number_of_subqueries = Column(Integer, default=0, nullable=False)
    rag_fusion_enabled = Column(Boolean, default=False, nullable=False)
    number_of_generated_queries = Column(Integer, default=0, nullable=False)
    selected_retrieval_strategy = Column(String(64), nullable=False)
    knowledge_base_ids = Column(JSON_TYPE, default=list)
    tool_ids = Column(JSON_TYPE, default=list)
    overall_confidence = Column(Float, default=0.0, nullable=False)
    decision_status = Column(String(64), nullable=False)
    fallback_reason = Column(String(255), nullable=True)
    processing_duration_ms = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("idx_a6_audit_tenant_req", "tenant_id", "request_id"),
    )


class Agent7TransformationRequestModel(Base):
    """Persists Agent 07 query transformation requests and validated execution plans."""
    __tablename__ = "agent_07_transformation_requests"

    request_id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=False, index=True)
    conversation_id = Column(String(64), nullable=False, index=True)
    original_query = Column(Text, nullable=False)
    resolved_query = Column(Text, nullable=True)
    primary_intent = Column(String(64), nullable=True)
    complexity_level = Column(String(32), nullable=True)
    status = Column(String(32), nullable=False, index=True)
    budget_summary = Column(JSON_TYPE, default=dict)
    execution_plan_json = Column(JSON_TYPE, default=dict)
    errors = Column(JSON_TYPE, default=list)
    processing_duration_ms = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("idx_a7_req_tenant_user", "tenant_id", "user_id", "request_id"),
    )


class Agent7QueryLineageModel(Base):
    """Lineage and relationship table for every query generated or validated by Agent 07."""
    __tablename__ = "agent_07_query_lineage"

    id = Column(Integer, primary_key=True, autoincrement=True)
    query_id = Column(String(64), nullable=False, index=True)
    request_id = Column(String(64), ForeignKey("agent_07_transformation_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    original_query_id = Column(String(64), nullable=False, index=True)
    parent_query_id = Column(String(64), nullable=True, index=True)
    transformation_method = Column(String(32), nullable=False)
    query_type = Column(String(32), nullable=False)
    query_text = Column(Text, nullable=False)
    dependencies = Column(JSON_TYPE, default=list)
    validation_status = Column(String(32), nullable=False)
    execution_status = Column(String(32), nullable=False)
    model_version = Column(String(64), nullable=True)
    prompt_version = Column(String(32), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)

    __table_args__ = (
        Index("idx_a7_lin_req_qid", "request_id", "query_id"),
    )


class SparseDocumentModel(Base):
    """Persisted lexical BM25 document chunk & positional inverted metadata for Agent 09."""
    __tablename__ = "agent_09_sparse_documents"

    id = Column(String(128), primary_key=True, index=True)  # index_name:tenant_id:document_id:doc_ver:chunk_id
    index_name = Column(String(128), nullable=False, index=True)
    index_version = Column(String(32), default="v1", nullable=False)
    analyzer_version = Column(String(32), default="v1", nullable=False)
    tenant_id = Column(String(64), nullable=False, index=True)
    document_id = Column(String(64), nullable=False, index=True)
    document_version = Column(Integer, default=1, nullable=False)
    parent_chunk_id = Column(String(64), nullable=True, index=True)
    chunk_id = Column(String(64), nullable=False, index=True)
    knowledge_base_id = Column(String(64), nullable=True, index=True)
    domain = Column(String(64), default="GENERAL", nullable=False, index=True)
    subdomain = Column(String(64), default="OVERVIEW", nullable=True)
    document_type = Column(String(64), default="GENERAL", nullable=False)
    department = Column(String(64), nullable=True, index=True)
    language = Column(String(16), default="en", nullable=False, index=True)
    document_status = Column(String(32), default="INDEXED", nullable=False, index=True)
    is_active = Column(Boolean, default=True, nullable=False, index=True)
    sensitivity_level = Column(String(32), default="public", nullable=False, index=True)
    allowed_roles = Column(JSON_TYPE, default=list)
    allowed_group_ids = Column(JSON_TYPE, default=list)
    effective_date = Column(String(32), nullable=True, index=True)
    page_number = Column(Integer, default=1, nullable=False)
    chunk_type = Column(String(32), default="child", nullable=False)
    content_hash = Column(String(64), nullable=False, index=True)

    # Multi-field lexical texts
    title = Column(Text, default="", nullable=False)
    section_heading = Column(Text, default="", nullable=False)
    keywords_text = Column(Text, default="", nullable=False)
    body = Column(Text, default="", nullable=False)

    # Precomputed multi-field positional inverted representations & exact structured extractions
    field_positions = Column(JSON_TYPE, default=dict)  # {field: {token: [positions]}}
    field_lengths = Column(JSON_TYPE, default=dict)  # {field: token_count}
    identifiers = Column(JSON_TYPE, default=list)  # [{type, original, normalized, hierarchy}]
    exact_identifier_tokens = Column(JSON_TYPE, default=list)
    entities = Column(JSON_TYPE, default=list)  # [{type, text, canonical}]
    amounts = Column(JSON_TYPE, default=list)  # [{currency, amount, original}]
    dates = Column(JSON_TYPE, default=list)  # [{iso, original, ambiguous}]
    custom_metadata = Column(JSON_TYPE, default=dict)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_a9_sparse_tenant_active", "index_name", "tenant_id", "is_active"),
        Index("idx_a9_sparse_doc_ver", "tenant_id", "document_id", "document_version"),
        Index("idx_a9_sparse_chunk", "tenant_id", "chunk_id"),
    )


class SparseIndexJobModel(Base):
    """Lifecycle & DLQ status tracking table for Agent 09 lexical indexing jobs."""
    __tablename__ = "agent_09_sparse_index_jobs"

    job_id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    document_id = Column(String(64), nullable=False, index=True)
    document_version = Column(Integer, default=1, nullable=False)
    index_name = Column(String(128), nullable=False)
    index_version = Column(String(32), default="v1", nullable=False)
    status = Column(String(32), default="QUEUED", nullable=False, index=True)  # QUEUED|PROCESSING|VALIDATING|INDEXED|FAILED
    total_chunks = Column(Integer, default=0, nullable=False)
    indexed_chunks = Column(Integer, default=0, nullable=False)
    failed_chunks = Column(Integer, default=0, nullable=False)
    retry_count = Column(Integer, default=0, nullable=False)
    dead_letter_payload = Column(JSON_TYPE, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_a9_job_tenant_doc", "tenant_id", "document_id"),
        Index("idx_a9_job_status", "status"),
    )


class Agent12EvaluationRecordModel(Base):
    """Audit & state-persistence table for Agent 12 evidence evaluations (stores metadata, never raw chunk text)."""
    __tablename__ = "agent_12_evaluations"

    evaluation_id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=True, index=True)
    conversation_id = Column(String(64), nullable=True, index=True)
    trace_id = Column(String(128), nullable=True, index=True)
    retrieval_round = Column(Integer, default=1, nullable=False)
    checkpoint_id = Column(String(64), nullable=True, index=True)
    decision = Column(String(48), nullable=False, index=True)
    crag_label = Column(String(24), nullable=False, index=True)
    overall_sufficiency_score = Column(Float, default=0.0, nullable=False)
    relevance_score = Column(Float, default=0.0, nullable=False)
    coverage_score = Column(Float, default=0.0, nullable=False)
    authority_score = Column(Float, default=0.0, nullable=False)
    freshness_score = Column(Float, default=0.0, nullable=False)
    diversity_score = Column(Float, default=0.0, nullable=False)
    contradiction_count = Column(Integer, default=0, nullable=False)
    unresolved_critical_contradictions = Column(Integer, default=0, nullable=False)
    evidence_ids = Column(JSON_TYPE, default=list, nullable=False)
    selected_evidence_ids = Column(JSON_TYPE, default=list, nullable=False)
    component_coverage = Column(JSON_TYPE, default=dict, nullable=False)
    contradiction_records = Column(JSON_TYPE, default=list, nullable=False)
    reflection_signals = Column(JSON_TYPE, default=dict, nullable=False)
    adaptive_action = Column(JSON_TYPE, nullable=True)
    retry_history = Column(JSON_TYPE, default=list, nullable=False)
    policy_versions = Column(JSON_TYPE, default=dict, nullable=False)
    hard_gates_triggered = Column(JSON_TYPE, default=list, nullable=False)
    checkpoint_state = Column(JSON_TYPE, nullable=True)
    duration_ms = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_a12_tenant_req_round", "tenant_id", "request_id", "retrieval_round", unique=True),
        Index("idx_a12_tenant_decision", "tenant_id", "decision"),
    )


class Agent13ContextRecordModel(Base):
    """Audit, provenance & context-metadata table for Agent 13 Context Engineering packages."""
    __tablename__ = "agent_13_context_packages"

    context_id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=True, index=True)
    trace_id = Column(String(128), nullable=True, index=True)
    generation_model = Column(String(128), nullable=False)
    status = Column(String(48), nullable=False, index=True)
    input_evidence_count = Column(Integer, default=0, nullable=False)
    expanded_evidence_count = Column(Integer, default=0, nullable=False)
    deduplicated_count = Column(Integer, default=0, nullable=False)
    final_evidence_count = Column(Integer, default=0, nullable=False)
    compressed_count = Column(Integer, default=0, nullable=False)
    total_tokens = Column(Integer, default=0, nullable=False)
    token_budget = Column(Integer, default=0, nullable=False)
    evidence_provenance_ids = Column(JSON_TYPE, default=list, nullable=False)
    conflicts_metadata = Column(JSON_TYPE, default=list, nullable=False)
    question_coverage = Column(JSON_TYPE, default=dict, nullable=False)
    validation_summary = Column(JSON_TYPE, default=dict, nullable=False)
    warnings = Column(JSON_TYPE, default=list, nullable=False)
    package_snapshot = Column(JSON_TYPE, nullable=True)
    duration_ms = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_a13_tenant_req", "tenant_id", "request_id", unique=True),
        Index("idx_a13_tenant_status", "tenant_id", "status"),
    )


class GenerationRequestModel(Base):
    """Agent 14 top-level generation request audit record."""
    __tablename__ = "generation_requests"

    request_id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    user_id = Column(String(64), nullable=True, index=True)
    conversation_id = Column(String(64), nullable=True, index=True)
    context_package_id = Column(String(64), nullable=False, index=True)
    trace_id = Column(String(128), nullable=True, index=True)
    strategy = Column(String(48), nullable=False)
    generation_status = Column(String(48), nullable=False, index=True)
    prompt_version = Column(String(64), nullable=True)
    prompt_hash = Column(String(64), nullable=True)
    agent_version = Column(String(32), default="1.0.0", nullable=False)
    schema_version = Column(String(32), default="1.0.0", nullable=False)
    total_latency_ms = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_gen_req_tenant_ctx", "tenant_id", "context_package_id"),
    )


class PromptVersionModel(Base):
    """Immutable versioned prompt registry records with SHA-256 hash."""
    __tablename__ = "prompt_versions"

    prompt_hash = Column(String(64), primary_key=True, index=True)
    template_id = Column(String(64), nullable=False, index=True)
    prompt_version = Column(String(32), nullable=False)
    task_profile = Column(String(48), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class GenerationAttemptModel(Base):
    """Individual LLM provider invocation attempts, tokens & retries."""
    __tablename__ = "generation_attempts"

    attempt_id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("generation_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    attempt_number = Column(Integer, default=1, nullable=False)
    provider = Column(String(64), nullable=False)
    model = Column(String(128), nullable=False)
    model_version = Column(String(64), nullable=True)
    temperature = Column(Float, default=0.1, nullable=False)
    max_output_tokens = Column(Integer, default=1024, nullable=False)
    input_tokens = Column(Integer, default=0, nullable=False)
    output_tokens = Column(Integer, default=0, nullable=False)
    latency_ms = Column(Float, default=0.0, nullable=False)
    status = Column(String(32), nullable=False)
    error_code = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class GenerationOutputModel(Base):
    """Validated final generation output metadata (references context_package_id cleanly)."""
    __tablename__ = "generation_outputs"

    output_id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("generation_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    status = Column(String(48), nullable=False)
    answer_summary = Column(Text, nullable=False)
    limitations = Column(JSON_TYPE, default=list, nullable=False)
    citation_coverage = Column(Float, default=0.0, nullable=False)
    grounding_score = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class GeneratedClaimModel(Base):
    """Structured factual claim verification record."""
    __tablename__ = "generated_claims"

    id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("generation_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    claim_id = Column(String(32), nullable=False)
    claim_text = Column(Text, nullable=False)
    grounding_status = Column(String(48), nullable=False)
    entailment_score = Column(Float, default=0.0, nullable=False)
    numerical_valid = Column(Boolean, default=True, nullable=False)
    cited_chunk_ids = Column(JSON_TYPE, default=list, nullable=False)


class GeneratedCitationModel(Base):
    """Validated claim-to-chunk provenance reference."""
    __tablename__ = "generated_citations"

    id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("generation_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    chunk_id = Column(String(64), nullable=False, index=True)
    document_id = Column(String(64), nullable=False, index=True)
    page_number = Column(Integer, nullable=True)
    section_path = Column(String(255), nullable=True)
    document_version = Column(Integer, nullable=True)
    is_valid = Column(Boolean, default=True, nullable=False)


class GenerationValidationResultModel(Base):
    """Aggregate grounding, numerical, temporal, consistency & output-safety scorecard."""
    __tablename__ = "generation_validation_results"

    id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("generation_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    grounding_passed = Column(Boolean, default=False, nullable=False)
    citations_passed = Column(Boolean, default=False, nullable=False)
    numerical_passed = Column(Boolean, default=True, nullable=False)
    temporal_passed = Column(Boolean, default=True, nullable=False)
    consistency_passed = Column(Boolean, default=True, nullable=False)
    safety_passed = Column(Boolean, default=True, nullable=False)
    details = Column(JSON_TYPE, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class VerificationRequestModel(Base):
    """Agent 15 claim & citation verification request audit header."""
    __tablename__ = "verification_requests"

    request_id = Column(String(64), primary_key=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    knowledge_base_id = Column(String(64), nullable=True, index=True)
    trace_id = Column(String(128), nullable=True, index=True)
    overall_status = Column(String(48), nullable=False, index=True)
    confidence = Column(Float, default=0.0, nullable=False)
    regeneration_count = Column(Integer, default=0, nullable=False)
    verification_version = Column(String(32), default="1.0.0", nullable=False)
    duration_ms = Column(Float, default=0.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    __table_args__ = (
        Index("idx_ver_req_tenant_status", "tenant_id", "overall_status"),
    )


class VerificationClaimModel(Base):
    """Atomic extracted claims & individual verification verdicts."""
    __tablename__ = "verification_claims"

    id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("verification_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    claim_id = Column(String(32), nullable=False)
    claim_type = Column(String(32), nullable=False)
    verdict = Column(String(48), nullable=False)
    severity = Column(String(24), default="MEDIUM", nullable=False)
    confidence = Column(Float, default=0.0, nullable=False)
    claim_hash = Column(String(64), nullable=False)
    details = Column(JSON_TYPE, default=dict, nullable=False)


class ClaimEvidenceMappingModel(Base):
    """Many-to-many claim-to-approved-chunk alignment mappings with span offsets."""
    __tablename__ = "claim_evidence_mappings"

    id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("verification_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    claim_id = Column(String(32), nullable=False, index=True)
    chunk_id = Column(String(64), nullable=False, index=True)
    document_id = Column(String(64), nullable=False)
    span_start = Column(Integer, default=0, nullable=False)
    span_end = Column(Integer, default=0, nullable=False)
    alignment_score = Column(Float, default=0.0, nullable=False)
    nli_label = Column(String(24), default="NEUTRAL", nullable=False)


class CitationValidationRecordModel(Base):
    """Citation registry & semantic support audit records."""
    __tablename__ = "citation_validation_results"

    id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("verification_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    citation_id = Column(String(64), nullable=False)
    chunk_id = Column(String(64), nullable=False, index=True)
    document_id = Column(String(64), nullable=True)
    validation_status = Column(String(48), nullable=False)
    is_valid = Column(Boolean, default=False, nullable=False)
    details = Column(JSON_TYPE, default=dict, nullable=False)


class VerificationReportModel(Base):
    """Aggregate structured Agent 15 verification scorecard & checkpoint snapshot."""
    __tablename__ = "verification_reports"

    report_id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("verification_requests.request_id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    overall_status = Column(String(48), nullable=False)
    next_action = Column(String(48), nullable=False)
    report_payload = Column(JSON_TYPE, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class CorrectionAttemptModel(Base):
    """Targeted Agent 15 -> Agent 14 regeneration correction attempts."""
    __tablename__ = "correction_attempts"

    attempt_id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), ForeignKey("verification_requests.request_id", ondelete="CASCADE"), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    attempt_number = Column(Integer, default=1, nullable=False)
    failed_claim_ids = Column(JSON_TYPE, default=list, nullable=False)
    correction_reason = Column(Text, nullable=False)
    outcome_status = Column(String(48), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class VerificationAuditLogModel(Base):
    """Immutable security & verification audit events scoped by tenant."""
    __tablename__ = "verification_audit_logs"

    log_id = Column(String(64), primary_key=True, index=True)
    request_id = Column(String(64), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    event_type = Column(String(64), nullable=False)
    severity = Column(String(24), nullable=False)
    message = Column(Text, nullable=False)
    event_metadata = Column(JSON_TYPE, default=dict, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)








