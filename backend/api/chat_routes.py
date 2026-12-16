"""Chat API routes routing every authenticated tenant query through Agent 05 into execution."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any
import uuid
from fastapi import APIRouter, Depends, Header, Request, Response
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import (
    AuthenticatedIdentity,
    resolve_client_ip,
)
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_05_query_intake_validation.app.middleware.tracing import build_trace_context
from agents.agent_05_query_intake_validation.app.repositories.conversation_repository import (
    ConversationRepository,
)
from agents.agent_05_query_intake_validation.app.schemas.validated_query import ValidatedQuery
from agents.agent_05_query_intake_validation.app.services.agent_dispatcher import (
    Agent06Dispatcher,
)
from agents.agent_05_query_intake_validation.app.services.intake_service import (
    QueryIntakeService,
)
from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
    RateLimitService,
)
from agents.agent_05_query_intake_validation.app.services.request_id_service import (
    RequestIdService,
)
from backend.memory.memory_service import ConversationMemoryManager, get_memory_manager
from database.models import UserSessionModel
from multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator import (
    ChatOrchestrator,
)

router = APIRouter(prefix="/chat", tags=["Chat & Multi-Agent Q&A"])

orchestrator = ChatOrchestrator()
_rate_limiter = RateLimitService()


class ChatRequest(BaseModel):
    """Payload for submitting a chat query bound strictly to the authenticated user's company tenant via Agent 05."""
    message: str | None = Field(default=None, description="User question or prompt")
    query: str | None = Field(default=None, description="Alias for user question or prompt")
    conversation_id: str | None = Field(default=None, description="Optional conversation tracking ID")
    session_id: str | None = Field(default=None, description="Optional session tracking ID")
    document_id: str | None = Field(default=None, description="Scope query to specific document ID")
    agent_mode: str = Field(default="auto", description="auto, ingestion_specialist, or rag_qa")

    @model_validator(mode="after")
    def _ensure_message_or_query(self) -> "ChatRequest":
        text = (self.message if self.message is not None else self.query) or ""
        if not text.strip():
            raise ValueError("Either 'message' or 'query' must be non-empty.")
        self.message = text
        return self


class CitationItem(BaseModel):
    citation_id: str
    file_name: str
    page_number: int
    element_type: str
    snippet: str


class OrchestrationTraceItem(BaseModel):
    step: int
    agent_id: str
    agent_name: str
    action: str
    duration_ms: float
    details: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """Response returned by the multi-agent orchestrator after Agent 05 validation & dispatch."""
    query: str
    response: str
    conversation_id: str | None = None
    standalone_query: str | None = None
    sources: list[CitationItem] = Field(default_factory=list)
    orchestration_trace: list[OrchestrationTraceItem] = Field(default_factory=list)
    latency_ms: float
    suggested_followups: list[str] = Field(default_factory=list)


def _resolve_or_create_session_binding(
    db: Session,
    *,
    identity: AuthenticatedIdentity,
    target_tenant: str,
    conversation_id: str | None,
    session_id: str | None,
    title_hint: str,
) -> tuple[str, str]:
    """Ensures every query carries a valid (conversation_id, session_id) for Agent 05 validation.
    Explicitly supplied unauthorized/expired IDs fail closed; owned conversations without an active
    session (e.g. reopened history or post-restart resume) receive a fresh session bound to that conversation.
    """
    conv_repo = ConversationRepository(db)

    if conversation_id and session_id:
        return conversation_id, session_id

    now = datetime.now(timezone.utc)
    if conversation_id and not session_id:
        conv = conv_repo.get_conversation_for_tenant(conversation_id=conversation_id, tenant_id=target_tenant)
        if not conv or str(conv.user_id) != str(identity.user_id):
            return conversation_id, "UNAUTHORIZED_CONVERSATION"

        active_sess = db.scalars(
            select(UserSessionModel).where(
                and_(
                    UserSessionModel.conversation_id == conversation_id,
                    UserSessionModel.tenant_id == target_tenant,
                    UserSessionModel.user_id == identity.user_id,
                    UserSessionModel.is_active.is_(True),
                    UserSessionModel.is_revoked.is_(False),
                    UserSessionModel.expires_at > now,
                )
            ).order_by(UserSessionModel.created_at.desc())
        ).first()
        if active_sess:
            return conversation_id, active_sess.id

        # Resume owned historical conversation by issuing a fresh active session bound to it
        new_sess = UserSessionModel(
            id=f"SESSION-{uuid.uuid4().hex[:12].upper()}",
            tenant_id=target_tenant,
            user_id=identity.user_id,
            conversation_id=conv.id,
            is_active=True,
            is_revoked=False,
            expires_at=now + timedelta(minutes=1440),
            created_at=now,
            last_seen_at=now,
        )
        db.add(new_sess)
        db.commit()
        db.refresh(new_sess)
        return conv.id, new_sess.id

    # When omitted (direct API call), reuse latest active owned conversation/session or provision one
    existing_sess = db.scalars(
        select(UserSessionModel).where(
            and_(
                UserSessionModel.tenant_id == target_tenant,
                UserSessionModel.user_id == identity.user_id,
                UserSessionModel.is_active.is_(True),
                UserSessionModel.is_revoked.is_(False),
                UserSessionModel.expires_at > now,
            )
        ).order_by(UserSessionModel.last_seen_at.desc())
    ).first()
    if existing_sess:
        return existing_sess.conversation_id, existing_sess.id

    conv, sess = conv_repo.create_conversation_with_session(
        tenant_id=target_tenant,
        user_id=identity.user_id,
        title=(title_hint or "Company Knowledge Chat")[:48],
    )
    return conv.id, sess.id


@router.post("", response_model=ChatResponse, summary="Send message through Agent 05 into Company RAG Execution")
async def send_chat_message(
    payload: ChatRequest,
    request: Request,
    response: Response,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    memory_manager: ConversationMemoryManager = Depends(get_memory_manager),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> ChatResponse:
    """Authenticates caller, routes query into Agent 05, loads persistent conversation memory,
    resolves follow-ups, executes ChromaDB retrieval & grounded synthesis, and persists turn/memory/checkpoints.
    """
    req_id = getattr(request.state, "request_id", None) or RequestIdService.generate_request_id()
    trace_id = getattr(request.state, "trace_id", None)
    traceparent = getattr(request.state, "traceparent", None)
    if not trace_id or not traceparent:
        trace_id, _, traceparent = build_trace_context(request.headers.get("traceparent"))
    corr_id = getattr(request.state, "correlation_id", None) or req_id
    received_at = getattr(request.state, "received_at", None) or datetime.now(timezone.utc)

    # Super Admins may inspect a specific tenant via X-Tenant-ID; Admins & Users stay locked to their own tenant
    target_tenant = identity.tenant_id
    if identity.role == "super_admin":
        hdr_tenant = request.headers.get("x-tenant-id")
        if hdr_tenant and hdr_tenant.strip():
            target_tenant = hdr_tenant.strip()

    effective_identity = (
        replace(identity, tenant_id=target_tenant)
        if target_tenant != identity.tenant_id
        else identity
    )

    conv_id, sess_id = _resolve_or_create_session_binding(
        db,
        identity=effective_identity,
        target_tenant=target_tenant,
        conversation_id=payload.conversation_id,
        session_id=payload.session_id,
        title_hint=payload.message or "",
    )

    # Wire Agent 05 Stage 12 Dispatcher -> Conversation Memory -> Agents 06-15 Execution
    downstream_holder: dict[str, Any] = {}
    memory_holder: dict[str, Any] = {}

    def _execute_after_agent05(validated_query: ValidatedQuery) -> dict[str, Any]:
        from agents.agent_06_query_intent_routing.app.schemas.request import ConversationTurn
        from agents.agent_06_query_intent_routing.interface import Agent06Interface
        from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface
        from agents.agent_08_dense_retrieval.interface import Agent08Interface
        from agents.agent_09_sparse_retrieval.interface import Agent09Interface
        from agents.agent_10_hybrid_retrieval_fusion.interface import Agent10Interface
        from agents.agent_11_cross_encoder_reranking.interface import Agent11Interface
        from agents.agent_12_evidence_evaluation_adaptive.interface import Agent12Interface
        from agents.agent_13_context_engineering_assembly.interface import Agent13Interface

        # Steps 2-6: Load recent PostgreSQL turns, ChromaDB semantic memories, rewrite follow-up, build context & checkpoint
        prepared_mem = memory_manager.prepare_context(
            db=db,
            tenant_id=validated_query.tenant_id,
            user_id=validated_query.user_id,
            conversation_id=validated_query.conversation_id,
            query=validated_query.normalized_query,
            request_id=validated_query.request_id,
        )
        memory_holder["prepared"] = prepared_mem

        if prepared_mem.rewrite_result.clarification_needed:
            clar_res = {
                "query": validated_query.original_query,
                "response": (
                    prepared_mem.rewrite_result.clarification_question
                    or "Could you clarify what policy, project, or document your question refers to?"
                ),
                "conversation_id": validated_query.conversation_id,
                "standalone_query": prepared_mem.standalone_query,
                "sources": [],
                "orchestration_trace": [
                    {
                        "step": 1,
                        "agent_id": "conversation_memory_manager",
                        "agent_name": "Persistent Conversation Memory (PostgreSQL + ChromaDB + LangGraph)",
                        "action": "Requested clarification for ambiguous follow-up without prior context",
                        "duration_ms": float(prepared_mem.metrics.get("prepare_total_latency_ms", 0.0)),
                        "details": dict(prepared_mem.metrics),
                    }
                ],
                "latency_ms": float(prepared_mem.metrics.get("prepare_total_latency_ms", 0.0)),
                "suggested_followups": [],
            }
            downstream_holder["result"] = clar_res
            return clar_res

        standalone_query = prepared_mem.standalone_query or validated_query.normalized_query
        effective_validated = (
            validated_query.model_copy(update={"normalized_query": standalone_query})
            if standalone_query != validated_query.normalized_query
            else validated_query
        )
        recent_dicts = list(prepared_mem.assembled_context.recent_messages)
        recent_turns = [
            ConversationTurn(role=m["role"], content=m["content"])
            for m in recent_dicts
            if m.get("role") and m.get("content")
        ]

        agent6_plan = Agent06Interface.plan_from_validated_query(
            effective_validated,
            db_session=db,
            conversation_context=recent_turns,
            document_id=payload.document_id,
        )
        agent7_plan = None
        agent8_plan = None
        agent9_plan = None
        agent10_plan = None
        agent11_plan = None
        agent12_plan = None
        agent13_plan = None
        if agent6_plan.execution_plan.route.value not in {
            "GENERAL_CONVERSATION",
            "ASK_CLARIFICATION",
            "REJECT_UNAUTHORIZED",
        }:
            agent7_plan = Agent07Interface.transform_from_upstream(
                validated_query=effective_validated,
                routing_plan=agent6_plan,
                db_session=db,
                conversation_messages=recent_dicts,
            )
            if getattr(agent7_plan, "status", None) != "NEEDS_CLARIFICATION":
                agent8_plan = Agent08Interface.retrieve_from_upstream(
                    validated_query=effective_validated,
                    routing_plan=agent6_plan,
                    transformation_plan=agent7_plan,
                    db_session=db,
                    document_filters=[payload.document_id] if payload.document_id else None,
                )
                agent9_plan = Agent09Interface.retrieve_from_upstream(
                    validated_query=effective_validated,
                    routing_plan=agent6_plan,
                    transformation_plan=agent7_plan,
                    db_session=db,
                    document_filters=[payload.document_id] if payload.document_id else None,
                )
                agent10_plan = Agent10Interface.fuse_from_upstream(
                    validated_query=effective_validated,
                    routing_plan=agent6_plan,
                    transformation_plan=agent7_plan,
                    dense_response=agent8_plan,
                    sparse_response=agent9_plan,
                )
                agent11_plan = Agent11Interface.rerank_from_upstream(
                    validated_query=effective_validated,
                    fusion_response=agent10_plan,
                    routing_plan=agent6_plan,
                    transformation_plan=agent7_plan,
                )
                agent7_plan, agent8_plan, agent9_plan, agent10_plan, agent11_plan, agent12_plan = (
                    Agent12Interface.run_adaptive_retrieval_cycle(
                        validated_query=effective_validated,
                        routing_plan=agent6_plan,
                        transformation_plan=agent7_plan,
                        agent8_plan=agent8_plan,
                        agent9_plan=agent9_plan,
                        agent10_plan=agent10_plan,
                        agent11_plan=agent11_plan,
                        db_session=db,
                        document_id=payload.document_id,
                        max_rounds=2,
                    )
                )
                agent13_plan = Agent13Interface.assemble_from_upstream(
                    validated_query=effective_validated,
                    evaluation_response=agent12_plan,
                    routing_plan=agent6_plan,
                    transformation_plan=agent7_plan,
                    db_session=db,
                )

        res = orchestrator.process_chat(
            message=standalone_query,
            tenant_id=effective_validated.tenant_id,
            document_id=payload.document_id,
            agent_mode=payload.agent_mode,
            execution_plan=agent6_plan,
            transformation_plan=agent7_plan,
            retrieval_plan=agent8_plan,
            sparse_plan=agent9_plan,
            fusion_plan=agent10_plan,
            rerank_plan=agent11_plan,
            evaluation_plan=agent12_plan,
            context_plan=agent13_plan,
            conversation_id=effective_validated.conversation_id,
            conversation_history=recent_dicts,
            conversation_memory_context=prepared_mem.assembled_context.formatted_memory_block,
            memory_metrics=prepared_mem.metrics,
        )
        res["conversation_id"] = effective_validated.conversation_id
        res["standalone_query"] = standalone_query
        downstream_holder["result"] = res
        return res

    dispatcher = Agent06Dispatcher(
        mode="internal",
        internal_handler=_execute_after_agent05,
    )
    intake_service = QueryIntakeService(
        db_session=db,
        rate_limiter=_rate_limiter,
        dispatcher=dispatcher,
    )

    intake_resp, extra_headers = await intake_service.process_chat_message(
        raw_payload={
            "conversation_id": conv_id,
            "session_id": sess_id,
            "message": payload.message,
        },
        identity=effective_identity,
        request_id=req_id,
        trace_id=trace_id,
        traceparent=traceparent,
        correlation_id=corr_id,
        client_ip=resolve_client_ip(request),
        received_at=received_at,
        idempotency_key=idempotency_key,
    )

    for hk, hv in extra_headers.items():
        response.headers[hk] = hv
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Trace-ID"] = trace_id
    response.headers["traceparent"] = traceparent

    result = dict(downstream_holder.get("result") or intake_resp.downstream_payload or {})
    trace_list = list(result.get("orchestration_trace") or [])
    trace_list.insert(
        0,
        {
            "step": 0,
            "agent_id": "agent_05_query_intake_validation",
            "agent_name": "Agent 05: Query Intake and Validation Agent",
            "action": f"Validated & dispatched query for user '{identity.username or identity.user_id}' in tenant '{intake_resp.tenant_id}' (lang={intake_resp.language})",
            "duration_ms": intake_resp.metadata.processing_duration_ms if intake_resp.metadata else 1.0,
            "details": {
                "request_id": intake_resp.request_id,
                "trace_id": intake_resp.trace_id,
                "tenant_id": intake_resp.tenant_id,
                "user_id": intake_resp.user_id,
                "conversation_id": intake_resp.conversation_id,
                "session_id": intake_resp.session_id,
                "language": intake_resp.language,
                "language_status": intake_resp.language_status,
                "dispatch_status": intake_resp.dispatch_status or "DISPATCHED_INTERNAL",
            },
        },
    )
    result["orchestration_trace"] = trace_list
    result.setdefault("conversation_id", intake_resp.conversation_id)

    # Step 8: Persist turn to PostgreSQL, embed user query in ChromaDB `conversation_memory`, summarize & checkpoint
    try:
        prep = memory_holder.get("prepared")
        memory_manager.persist_turn(
            db=db,
            tenant_id=target_tenant,
            user_id=effective_identity.user_id,
            conversation_id=intake_resp.conversation_id,
            session_id=intake_resp.session_id,
            user_query=intake_resp.original_query,
            assistant_response=result["response"],
            request_id=intake_resp.request_id,
            citations=result.get("sources", []),
            trace=trace_list,
            standalone_query=result.get("standalone_query"),
            parent_checkpoint_id=getattr(prep, "checkpoint_id", None),
        )
    except Exception:
        pass

    return ChatResponse(**result)
