"""Programmatic Python interface for Agent 05: Query Intake and Validation Agent.
Status: ACTIVE
"""
from datetime import datetime, timezone
from typing import Any, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.tracing import build_trace_context
from agents.agent_05_query_intake_validation.app.schemas.validated_query import ChatIntakeResponse
from agents.agent_05_query_intake_validation.app.services.intake_service import QueryIntakeService
from agents.agent_05_query_intake_validation.app.services.request_id_service import RequestIdService


class Agent05Interface:
    """In-process Python integration facade for Agent 05."""

    @staticmethod
    async def validate_and_dispatch(
        *,
        payload: dict[str, Any],
        identity: AuthenticatedIdentity,
        db_session: Optional[Session] = None,
        client_ip: str = "127.0.0.1",
        incoming_traceparent: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> tuple[ChatIntakeResponse, dict[str, str]]:
        """Runs deterministic 12-stage query intake and forwards ValidatedQuery to Agent 06."""
        own_session = db_session is None
        session = db_session or SyncSessionLocal()
        try:
            req_id = RequestIdService.generate_request_id()
            trace_id, _, traceparent = build_trace_context(incoming_traceparent)
            service = QueryIntakeService(db_session=session)
            return await service.process_chat_message(
                raw_payload=payload,
                identity=identity,
                request_id=req_id,
                trace_id=trace_id,
                traceparent=traceparent,
                correlation_id=req_id,
                client_ip=client_ip,
                received_at=datetime.now(timezone.utc),
                idempotency_key=idempotency_key,
            )
        finally:
            if own_session:
                session.close()
