"""Stage 10: Request Metadata Management & Durable Audit Persistence."""
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.exceptions import DependencyUnavailableError
from agents.agent_05_query_intake_validation.app.core.logging import logger
from agents.agent_05_query_intake_validation.app.core.metrics import DEPENDENCY_FAILURES_TOTAL
from agents.agent_05_query_intake_validation.app.repositories.request_repository import (
    RequestRepository,
)


class MetadataService:
    """Persists chat_requests telemetry and enforces query privacy/redaction policy."""

    def __init__(self, repo: RequestRepository):
        self.repo = repo

    @classmethod
    def from_session(cls, db_session: Session) -> "MetadataService":
        return cls(RequestRepository(db_session))

    def check_idempotency(
        self, tenant_id: str, user_id: str, idempotency_key: Optional[str]
    ):
        """Retrieves prior request matching (tenant_id, user_id, idempotency_key)."""
        if not idempotency_key:
            return None
        try:
            return self.repo.find_by_idempotency_key(tenant_id, user_id, idempotency_key)
        except Exception as exc:
            DEPENDENCY_FAILURES_TOTAL.labels(dependency="database").inc()
            raise DependencyUnavailableError(
                code="METADATA_STORE_UNAVAILABLE",
                message="Failed to verify idempotency store.",
            ) from exc

    def record_request(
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
        processing_duration_ms: float,
        received_at: datetime,
        idempotency_key: Optional[str] = None,
        idempotency_payload_hash: Optional[str] = None,
        fail_on_db_error: bool = True,
    ) -> None:
        """Persists audit/metadata row to chat_requests table."""
        stored_orig = original_query if settings.STORE_RAW_QUERY else "[REDACTED_BY_POLICY]"
        stored_norm = normalized_query if settings.STORE_RAW_QUERY else "[REDACTED_BY_POLICY]"

        try:
            self.repo.create_request_record(
                request_id=request_id,
                trace_id=trace_id,
                correlation_id=correlation_id,
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conversation_id,
                session_id=session_id,
                original_query=stored_orig,
                normalized_query=stored_norm,
                language=language,
                language_confidence=language_confidence,
                language_status=language_status,
                query_char_length=query_char_length,
                query_token_count=query_token_count,
                status=status,
                error_code=error_code,
                api_version=settings.API_VERSION,
                agent_version=settings.AGENT_VERSION,
                processing_duration_ms=round(processing_duration_ms, 3),
                received_at=received_at,
                completed_at=datetime.now(timezone.utc),
                idempotency_key=idempotency_key,
                idempotency_payload_hash=idempotency_payload_hash,
            )
        except Exception as exc:
            DEPENDENCY_FAILURES_TOTAL.labels(dependency="database").inc()
            logger.error("Failed to persist chat_requests metadata: %s", exc)
            if fail_on_db_error:
                raise DependencyUnavailableError(
                    code="METADATA_STORE_UNAVAILABLE",
                    message="Failed to persist request audit metadata.",
                ) from exc
