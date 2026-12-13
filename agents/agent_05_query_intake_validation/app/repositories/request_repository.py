"""Repository for durable chat_requests audit metadata and idempotency storage."""
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from sqlalchemy import and_, delete, select
from sqlalchemy.orm import Session

from database.models import ChatRequestModel


class RequestRepository:
    """ORM-safe repository managing chat_requests lifecycle and retention."""

    def __init__(self, session: Any):
        if hasattr(session, "_sync"):
            self.session: Session = session._sync
        elif hasattr(session, "sync_session"):
            self.session: Session = session.sync_session
        else:
            self.session: Session = session

    def find_by_idempotency_key(
        self, tenant_id: str, user_id: str, idempotency_key: str
    ) -> Optional[ChatRequestModel]:
        """Looks up a prior request scoped to (tenant_id, user_id, idempotency_key)."""
        stmt = (
            select(ChatRequestModel)
            .where(
                and_(
                    ChatRequestModel.tenant_id == tenant_id,
                    ChatRequestModel.user_id == user_id,
                    ChatRequestModel.idempotency_key == idempotency_key,
                )
            )
            .order_by(ChatRequestModel.id.desc())
        )
        return self.session.scalars(stmt).first()

    def get_by_request_id(self, request_id: str, tenant_id: Optional[str] = None) -> Optional[ChatRequestModel]:
        """Fetches a request record by request_id (optionally tenant-scoped)."""
        conditions = [ChatRequestModel.request_id == request_id]
        if tenant_id:
            conditions.append(ChatRequestModel.tenant_id == tenant_id)
        stmt = select(ChatRequestModel).where(and_(*conditions))
        return self.session.scalars(stmt).first()

    def create_request_record(
        self,
        *,
        request_id: str,
        trace_id: str,
        correlation_id: str,
        tenant_id: str,
        user_id: str,
        conversation_id: str,
        session_id: str,
        original_query: Optional[str],
        normalized_query: Optional[str],
        language: Optional[str],
        language_confidence: Optional[float],
        language_status: Optional[str],
        query_char_length: int,
        query_token_count: int,
        status: str,
        error_code: Optional[str],
        api_version: str,
        agent_version: str,
        processing_duration_ms: float,
        received_at: datetime,
        completed_at: Optional[datetime],
        idempotency_key: Optional[str] = None,
        idempotency_payload_hash: Optional[str] = None,
    ) -> ChatRequestModel:
        """Persists or updates a chat request metadata record transactionally (idempotent on request_id)."""
        existing = self.get_by_request_id(request_id)
        if existing is not None:
            existing.status = status
            existing.error_code = error_code
            existing.processing_duration_ms = processing_duration_ms
            existing.completed_at = completed_at
            self.session.commit()
            self.session.refresh(existing)
            return existing

        record = ChatRequestModel(
            request_id=request_id,
            trace_id=trace_id,
            correlation_id=correlation_id,
            idempotency_key=idempotency_key,
            idempotency_payload_hash=idempotency_payload_hash,
            tenant_id=tenant_id,
            user_id=user_id,
            conversation_id=conversation_id,
            session_id=session_id,
            original_query=original_query,
            normalized_query=normalized_query,
            language=language,
            language_confidence=language_confidence,
            language_status=language_status,
            query_char_length=query_char_length,
            query_token_count=query_token_count,
            status=status,
            error_code=error_code,
            api_version=api_version,
            agent_version=agent_version,
            processing_duration_ms=processing_duration_ms,
            received_at=received_at,
            completed_at=completed_at,
        )
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record

    def purge_expired_records(self, retention_days: int) -> int:
        """Deletes records older than retention_days according to data retention policy."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        stmt = delete(ChatRequestModel).where(ChatRequestModel.created_at < cutoff)
        res = self.session.execute(stmt)
        self.session.commit()
        return int(res.rowcount or 0)
