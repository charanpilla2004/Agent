"""Orchestrator coordinating Stages 1-12 of Agent 05: Query Intake & Validation."""
from datetime import datetime, timezone
import hashlib
import json
import time
from typing import Any, Optional
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.exceptions import (
    Agent05Error,
    IdempotencyConflictError,
)
from agents.agent_05_query_intake_validation.app.core.logging import logger
from agents.agent_05_query_intake_validation.app.core.metrics import (
    CHAT_REQUESTS_TOTAL,
    VALIDATION_LATENCY_SECONDS,
)
from agents.agent_05_query_intake_validation.app.core.security import (
    AuthenticatedIdentity,
    hash_ip,
)
from agents.agent_05_query_intake_validation.app.middleware.tracing import start_otel_span
from agents.agent_05_query_intake_validation.app.repositories.conversation_repository import (
    ConversationRepository,
)
from agents.agent_05_query_intake_validation.app.repositories.request_repository import (
    RequestRepository,
)
from agents.agent_05_query_intake_validation.app.schemas.validated_query import (
    ChatIntakeResponse,
    ValidatedQuery,
    ValidatedQueryMetadata,
)
from agents.agent_05_query_intake_validation.app.services.agent_dispatcher import (
    Agent06Dispatcher,
)
from agents.agent_05_query_intake_validation.app.services.conversation_validation import (
    ConversationValidationService,
)
from agents.agent_05_query_intake_validation.app.services.language_detection import (
    LanguageDetectionService,
)
from agents.agent_05_query_intake_validation.app.services.metadata_service import (
    MetadataService,
)
from agents.agent_05_query_intake_validation.app.services.query_length_validation import (
    QueryLengthValidationService,
)
from agents.agent_05_query_intake_validation.app.services.query_normalization import (
    QueryNormalizationService,
)
from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
    RateLimitResult,
    RateLimitService,
)
from agents.agent_05_query_intake_validation.app.services.schema_validation import (
    SchemaValidationService,
)


class QueryIntakeService:
    """Executes deterministic 12-stage query intake, security validation, and dispatch."""

    def __init__(
        self,
        db_session: Session,
        rate_limiter: Optional[RateLimitService] = None,
        language_detector: Optional[LanguageDetectionService] = None,
        normalizer: Optional[QueryNormalizationService] = None,
        length_validator: Optional[QueryLengthValidationService] = None,
        dispatcher: Optional[Agent06Dispatcher] = None,
    ):
        self.db_session = db_session
        self.conv_validator = ConversationValidationService(ConversationRepository(db_session))
        self.metadata_service = MetadataService(RequestRepository(db_session))
        self.rate_limiter = rate_limiter or RateLimitService()
        self.language_detector = language_detector or LanguageDetectionService()
        self.normalizer = normalizer or QueryNormalizationService()
        self.length_validator = length_validator or QueryLengthValidationService()
        self.dispatcher = dispatcher or Agent06Dispatcher()

    @staticmethod
    def _compute_payload_hash(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    async def process_chat_message(
        self,
        *,
        raw_payload: dict[str, Any],
        identity: AuthenticatedIdentity,
        request_id: str,
        trace_id: str,
        traceparent: str,
        correlation_id: str,
        client_ip: str,
        received_at: datetime,
        idempotency_key: Optional[str] = None,
    ) -> tuple[ChatIntakeResponse, dict[str, str]]:
        """Executes all 12 deterministic intake stages.
        Never dispatches to Agent 06 unless all validation and authorization stages pass.
        """
        t0 = time.perf_counter()
        conv_id = str(raw_payload.get("conversation_id", ""))[:64] if isinstance(raw_payload, dict) else ""
        sess_id = str(raw_payload.get("session_id", ""))[:64] if isinstance(raw_payload, dict) else ""
        orig_query: Optional[str] = None
        norm_query: Optional[str] = None
        char_len = 0
        token_count = 0
        lang_code: Optional[str] = None
        lang_conf: Optional[float] = None
        lang_status: Optional[str] = None
        rate_result: Optional[RateLimitResult] = None
        payload_hash = self._compute_payload_hash(raw_payload) if isinstance(raw_payload, dict) else ""

        with start_otel_span(
            "agent_05.query_intake",
            attributes={"agent": "agent_05", "tenant_id": identity.tenant_id},
        ):
            try:
                # 0. Idempotency Check (if Idempotency-Key header provided)
                if idempotency_key:
                    existing = self.metadata_service.check_idempotency(
                        identity.tenant_id, identity.user_id, idempotency_key
                    )
                    if existing:
                        if existing.idempotency_payload_hash and existing.idempotency_payload_hash != payload_hash:
                            raise IdempotencyConflictError()
                        if existing.status == "VALIDATED":
                            meta = ValidatedQueryMetadata(
                                query_char_length=existing.query_char_length,
                                normalized_char_length=len(existing.normalized_query or ""),
                                query_token_count=existing.query_token_count,
                                language_confidence=existing.language_confidence,
                                api_version=existing.api_version,
                                agent_version=existing.agent_version,
                                processing_duration_ms=existing.processing_duration_ms,
                                correlation_id=existing.correlation_id or correlation_id,
                                auth_method=identity.auth_method,
                                client_ip_hash=hash_ip(client_ip),
                            )
                            replay_resp = ChatIntakeResponse(
                                request_id=existing.request_id,
                                trace_id=existing.trace_id,
                                tenant_id=existing.tenant_id,
                                user_id=existing.user_id,
                                user_role=identity.role,
                                conversation_id=existing.conversation_id,
                                session_id=existing.session_id,
                                original_query=existing.original_query or "",
                                normalized_query=existing.normalized_query or "",
                                language=existing.language or "und",
                                language_name=existing.language or "Unknown",
                                language_status=existing.language_status or "UNKNOWN",
                                received_at=existing.received_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                                traceparent=traceparent,
                                dispatch_status="IDEMPOTENT_REPLAY",
                                next_agent=self.dispatcher.NEXT_AGENT_ID,
                                metadata=meta,
                            )
                            return replay_resp, {"X-Idempotent-Replay": "true"}

                # Stage 2: Strict Pydantic Request Schema Validation
                req = SchemaValidationService.validate_chat_request(raw_payload)
                conv_id = req.conversation_id
                sess_id = req.session_id

                # Stage 11: Distributed Sliding-Window Rate Limiting (after auth & schema)
                rate_result = await self.rate_limiter.enforce(
                    user_id=identity.user_id,
                    tenant_id=identity.tenant_id,
                    client_ip=client_ip,
                )

                # Stage 3: Conversation & Session Ownership / Tenant Validation (fail closed)
                conv_ctx = self.conv_validator.validate(
                    identity=identity,
                    conversation_id=req.conversation_id,
                    session_id=req.session_id,
                )

                # Stage 4, 7 & 9: Malformed Input Safety + NFC Normalization + Original Preservation
                orig_query, norm_query = self.normalizer.normalize(req.message)

                # Stage 5: Empty Query, Char Bounds & Tokenizer-Aware Token Limits
                char_len, token_count = self.length_validator.validate(norm_query)

                # Stage 6: Deterministic Language Detection
                lang_res = self.language_detector.detect(norm_query)
                lang_code = lang_res.language
                lang_conf = lang_res.confidence
                lang_status = lang_res.language_status

                duration_ms = (time.perf_counter() - t0) * 1000.0
                received_iso = received_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

                # Stage 12a: Build Immutable ValidatedQuery Contract
                metadata = ValidatedQueryMetadata(
                    query_char_length=char_len,
                    normalized_char_length=len(norm_query),
                    query_token_count=token_count,
                    language_confidence=lang_conf,
                    detected_languages=lang_res.detected_languages,
                    api_version=settings.API_VERSION,
                    agent_version=settings.AGENT_VERSION,
                    processing_duration_ms=round(duration_ms, 3),
                    correlation_id=correlation_id,
                    auth_method=identity.auth_method,
                    document_access_scope={
                        "tenant_id": identity.tenant_id,
                        "user_id": identity.user_id,
                        "user_role": identity.role,
                        "group_ids": list(identity.group_ids),
                        "conversation_allowed_roles": list(conv_ctx.allowed_roles),
                        "enforce_document_acl": True,
                    },
                    normalization_policy=self.normalizer.policy.to_dict(),
                    client_ip_hash=hash_ip(client_ip),
                )

                validated_query = ValidatedQuery(
                    request_id=request_id,
                    trace_id=trace_id,
                    traceparent=traceparent,
                    tenant_id=identity.tenant_id,
                    user_id=identity.user_id,
                    user_role=identity.role,
                    conversation_id=req.conversation_id,
                    session_id=req.session_id,
                    original_query=orig_query,
                    normalized_query=norm_query,
                    language=lang_res.language,
                    language_name=lang_res.language_name,
                    language_status=lang_res.language_status,
                    received_at=received_iso,
                    status="VALIDATED",
                    metadata=metadata,
                )

                # Stage 10: Persist Request Metadata
                self.metadata_service.record_request(
                    request_id=request_id,
                    trace_id=trace_id,
                    correlation_id=correlation_id,
                    tenant_id=identity.tenant_id,
                    user_id=identity.user_id,
                    conversation_id=req.conversation_id,
                    session_id=req.session_id,
                    original_query=orig_query,
                    normalized_query=norm_query,
                    language=lang_code,
                    language_confidence=lang_conf,
                    language_status=lang_status,
                    query_char_length=char_len,
                    query_token_count=token_count,
                    status="VALIDATED",
                    error_code=None,
                    processing_duration_ms=duration_ms,
                    received_at=received_at,
                    idempotency_key=idempotency_key,
                    idempotency_payload_hash=payload_hash,
                    fail_on_db_error=True,
                )

                # Stage 12b: Dispatch ValidatedQuery to Agent 06
                if isinstance(self.dispatcher, Agent06Dispatcher):
                    dispatch_info = await self.dispatcher.dispatch(validated_query, db_session=self.db_session)
                else:
                    dispatch_info = await self.dispatcher.dispatch(validated_query)

                CHAT_REQUESTS_TOTAL.labels(status="VALIDATED", error_code="NONE").inc()
                VALIDATION_LATENCY_SECONDS.labels(status="VALIDATED").observe(duration_ms / 1000.0)
                logger.info(
                    "Validated chat request tenant=%s user=%s conv=%s lang=%s status=%s duration_ms=%.2f",
                    identity.tenant_id,
                    identity.user_id,
                    req.conversation_id,
                    lang_code,
                    lang_status,
                    duration_ms,
                )

                resp = ChatIntakeResponse(
                    request_id=validated_query.request_id,
                    trace_id=validated_query.trace_id,
                    tenant_id=validated_query.tenant_id,
                    user_id=validated_query.user_id,
                    user_role=validated_query.user_role,
                    conversation_id=validated_query.conversation_id,
                    session_id=validated_query.session_id,
                    original_query=validated_query.original_query,
                    normalized_query=validated_query.normalized_query,
                    language=validated_query.language,
                    language_name=validated_query.language_name,
                    language_status=validated_query.language_status,
                    status="VALIDATED",
                    received_at=validated_query.received_at,
                    traceparent=validated_query.traceparent,
                    dispatch_status=dispatch_info.get("dispatch_status", "DISPATCHED"),
                    next_agent=dispatch_info.get("next_agent", self.dispatcher.NEXT_AGENT_ID),
                    metadata=validated_query.metadata,
                    downstream_payload=dispatch_info.get("downstream"),
                )
                return resp, (rate_result.to_headers() if rate_result else {})

            except Agent05Error as exc:
                duration_ms = (time.perf_counter() - t0) * 1000.0
                CHAT_REQUESTS_TOTAL.labels(status="REJECTED", error_code=exc.code).inc()
                VALIDATION_LATENCY_SECONDS.labels(status="REJECTED").observe(duration_ms / 1000.0)
                logger.warning(
                    "Rejected chat request code=%s http=%s tenant=%s user=%s duration_ms=%.2f",
                    exc.code,
                    exc.http_status,
                    identity.tenant_id,
                    identity.user_id,
                    duration_ms,
                )
                # Best-effort audit persistence for rejected requests (do not overwrite domain error)
                if exc.code not in {"CONVERSATION_STORE_UNAVAILABLE", "METADATA_STORE_UNAVAILABLE"}:
                    self.metadata_service.record_request(
                        request_id=request_id,
                        trace_id=trace_id,
                        correlation_id=correlation_id,
                        tenant_id=identity.tenant_id,
                        user_id=identity.user_id,
                        conversation_id=conv_id or "UNKNOWN",
                        session_id=sess_id or "UNKNOWN",
                        original_query=orig_query,
                        normalized_query=norm_query,
                        language=lang_code,
                        language_confidence=lang_conf,
                        language_status=lang_status,
                        query_char_length=char_len,
                        query_token_count=token_count,
                        status="REJECTED",
                        error_code=exc.code,
                        processing_duration_ms=duration_ms,
                        received_at=received_at,
                        idempotency_key=None,
                        idempotency_payload_hash=None,
                        fail_on_db_error=False,
                    )
                raise
