"""Agent 05 Chat Intake and Conversation API routes (thin transport layer)."""
from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Body, Depends, Header, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.exceptions import Agent05Error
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
from agents.agent_05_query_intake_validation.app.schemas.chat_request import (
    CreateConversationRequest,
)
from agents.agent_05_query_intake_validation.app.schemas.error_response import (
    ErrorDetail,
    ErrorResponse,
)
from agents.agent_05_query_intake_validation.app.schemas.validated_query import (
    ChatIntakeResponse,
)
from agents.agent_05_query_intake_validation.app.services.agent_dispatcher import (
    Agent06Dispatcher,
)
from agents.agent_05_query_intake_validation.app.services.intake_service import (
    QueryIntakeService,
)
from agents.agent_05_query_intake_validation.app.services.malformed_input_detection import (
    MalformedInputDetector,
)
from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
    RateLimitService,
)
from agents.agent_05_query_intake_validation.app.services.request_id_service import (
    RequestIdService,
)
from backend.memory.memory_service import ConversationMemoryManager, get_memory_manager

router = APIRouter(prefix="/chat", tags=["Agent 05: Query Intake & Validation"])
conversations_router = APIRouter(prefix="/conversations", tags=["Conversations & Memory"])

# Shared stateless/configured singletons replaceable via FastAPI dependency overrides in tests
_default_rate_limiter = RateLimitService()
_default_dispatcher = Agent06Dispatcher()


def get_rate_limiter() -> RateLimitService:
    return _default_rate_limiter


def get_dispatcher() -> Agent06Dispatcher:
    return _default_dispatcher


def _ensure_request_context(request: Request) -> tuple[str, str, str, str, datetime]:
    req_id = getattr(request.state, "request_id", None) or RequestIdService.generate_request_id()
    trace_id = getattr(request.state, "trace_id", None)
    traceparent = getattr(request.state, "traceparent", None)
    if not trace_id or not traceparent:
        trace_id, _, traceparent = build_trace_context(request.headers.get("traceparent"))
    corr_id = getattr(request.state, "correlation_id", None) or req_id
    received_at = getattr(request.state, "received_at", None) or datetime.now(timezone.utc)
    request.state.request_id = req_id
    request.state.trace_id = trace_id
    request.state.traceparent = traceparent
    request.state.correlation_id = corr_id
    request.state.received_at = received_at
    return req_id, trace_id, traceparent, corr_id, received_at


@router.post(
    "/messages",
    response_model=ChatIntakeResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Stage 1-12: Authenticated Query Intake & Validation",
)
async def submit_chat_message(
    request: Request,
    response: Response,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    rate_limiter: RateLimitService = Depends(get_rate_limiter),
    dispatcher: Agent06Dispatcher = Depends(get_dispatcher),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
):
    """Receives, authenticates, validates, normalizes, and dispatches user chat queries."""
    req_id, trace_id, traceparent, corr_id, received_at = _ensure_request_context(request)
    raw_bytes = await request.body()
    raw_payload = MalformedInputDetector.parse_json_bytes(raw_bytes)

    intake_service = QueryIntakeService(
        db_session=db,
        rate_limiter=rate_limiter,
        dispatcher=dispatcher,
    )
    result, extra_headers = await intake_service.process_chat_message(
        raw_payload=raw_payload,
        identity=identity,
        request_id=req_id,
        trace_id=trace_id,
        traceparent=traceparent,
        correlation_id=corr_id,
        client_ip=resolve_client_ip(request),
        received_at=received_at,
        idempotency_key=idempotency_key,
    )
    for k, v in extra_headers.items():
        response.headers[k] = v
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Trace-ID"] = trace_id
    response.headers["traceparent"] = traceparent
    return result


@router.post(
    "/conversations",
    status_code=status.HTTP_201_CREATED,
    summary="Create Owned Conversation & Session",
)
@conversations_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    summary="Create Owned Conversation & Session",
)
async def create_conversation_and_session(
    request: Request,
    payload: CreateConversationRequest = Body(default_factory=CreateConversationRequest),
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
):
    """Creates an active conversation and bound session owned by the verified caller."""
    req_id, trace_id, traceparent, _, _ = _ensure_request_context(request)
    repo = ConversationRepository(db)
    existing_conv = repo.get_conversation_by_id(payload.conversation_id) if payload.conversation_id else None
    if existing_conv:
        raise Agent05Error(
            code="CONVERSATION_ALREADY_EXISTS",
            message="Conversation identifier is already in use.",
            http_status=status.HTTP_409_CONFLICT,
        )

    conv, sess = repo.create_conversation_with_session(
        tenant_id=identity.tenant_id,
        user_id=identity.user_id,
        title=payload.title or "New RAG Conversation",
        conversation_id=payload.conversation_id,
        session_id=payload.session_id,
        session_ttl_minutes=payload.session_ttl_minutes,
    )
    return JSONResponse(
        status_code=status.HTTP_201_CREATED,
        content={
            "request_id": req_id,
            "trace_id": trace_id,
            "conversation_id": conv.id,
            "session_id": sess.id,
            "tenant_id": conv.tenant_id,
            "user_id": conv.user_id,
            "expires_at": sess.expires_at.isoformat(),
        },
        headers={"X-Request-ID": req_id, "traceparent": traceparent},
    )


@router.get(
    "/conversations",
    summary="List Caller's Active Conversations",
)
@conversations_router.get(
    "",
    summary="List Caller's Active Conversations",
)
async def list_conversations(
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
):
    """Lists active conversations owned by the verified caller within their tenant."""
    repo = ConversationRepository(db)
    convs = repo.list_user_conversations(tenant_id=identity.tenant_id, user_id=identity.user_id)
    return {
        "tenant_id": identity.tenant_id,
        "user_id": identity.user_id,
        "conversations": [
            {
                "conversation_id": c.id,
                "title": c.title,
                "status": c.status,
                "created_at": c.created_at.isoformat() if c.created_at else None,
                "updated_at": c.updated_at.isoformat() if c.updated_at else None,
            }
            for c in convs
        ],
    }


@router.delete(
    "/conversations/{conversation_id}",
    summary="Delete Caller's Conversation",
)
@conversations_router.delete(
    "/{conversation_id}",
    summary="Delete Caller's Conversation",
)
async def delete_conversation(
    conversation_id: str,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    memory_manager: ConversationMemoryManager = Depends(get_memory_manager),
):
    """Deletes an owned conversation, DB messages/checkpoints, and ChromaDB semantic memories."""
    repo = ConversationRepository(db)
    conv = repo.get_conversation_for_tenant(
        conversation_id=conversation_id, tenant_id=identity.tenant_id
    )
    if not conv or str(conv.user_id) != identity.user_id:
        raise Agent05Error(
            code="CONVERSATION_ACCESS_DENIED",
            message="Conversation not found or access denied.",
            http_status=status.HTTP_403_FORBIDDEN,
        )
    memory_manager.delete_conversation(
        db=db,
        tenant_id=identity.tenant_id,
        user_id=identity.user_id,
        conversation_id=conversation_id,
    )
    return {
        "status": "deleted",
        "conversation_id": conversation_id,
        "tenant_id": identity.tenant_id,
    }


@router.get(
    "/conversations/{conversation_id}/messages",
    summary="Get Conversation Turn History",
)
@conversations_router.get(
    "/{conversation_id}/messages",
    summary="Get Conversation Turn History",
)
async def get_conversation_history(
    conversation_id: str,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
):
    """Returns persisted message history strictly for an owned conversation in caller's tenant."""
    repo = ConversationRepository(db)
    conv = repo.get_conversation_for_tenant(conversation_id=conversation_id, tenant_id=identity.tenant_id)
    if not conv or str(conv.user_id) != identity.user_id:
        raise Agent05Error(
            code="CONVERSATION_ACCESS_DENIED",
            message="Conversation not found or access denied.",
            http_status=status.HTTP_403_FORBIDDEN,
        )
    msgs = repo.get_conversation_messages(
        tenant_id=identity.tenant_id,
        user_id=identity.user_id,
        conversation_id=conversation_id,
    )
    return {
        "conversation_id": conv.id,
        "title": conv.title,
        "tenant_id": identity.tenant_id,
        "messages": [
            {
                "message_id": m.message_id,
                "role": m.role,
                "content": m.content,
                "citations": m.citations or [],
                "trace": m.trace or [],
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in msgs
        ],
    }
