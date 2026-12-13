"""Stage 3: Fail-Closed Conversation & Session Ownership Validation Service."""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.exceptions import (
    AuthorizationError,
    DependencyUnavailableError,
)
from agents.agent_05_query_intake_validation.app.core.metrics import (
    AUTHZ_FAILURES_TOTAL,
    DEPENDENCY_FAILURES_TOTAL,
)
from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.repositories.conversation_repository import (
    ConversationRepository,
)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class ValidatedConversationContext:
    """Verified conversation and session metadata for downstream scoping."""

    conversation_id: str
    session_id: str
    owner_user_id: str
    tenant_id: str
    allowed_roles: tuple[str, ...]
    allowed_group_ids: tuple[str, ...]


class ConversationValidationService:
    """Enforces conversation ownership, session binding, expiration, revocation, and tenant isolation."""

    def __init__(self, repo: ConversationRepository):
        self.repo = repo

    @classmethod
    def from_session(cls, db_session: Session) -> "ConversationValidationService":
        return cls(ConversationRepository(db_session))

    def validate(
        self,
        identity: AuthenticatedIdentity,
        conversation_id: str,
        session_id: str,
    ) -> ValidatedConversationContext:
        """Executes fail-closed authorization checks without leaking cross-tenant existence."""
        try:
            conv = self.repo.get_conversation_by_id(conversation_id)
            sess = self.repo.get_session_by_id(session_id)
        except Exception as exc:
            DEPENDENCY_FAILURES_TOTAL.labels(dependency="database").inc()
            raise DependencyUnavailableError(
                code="CONVERSATION_STORE_UNAVAILABLE",
                message="Unable to verify conversation and session authorization.",
            ) from exc

        # 1. Conversation existence & strict tenant isolation (uniform error avoids cross-tenant probing)
        if not conv or str(conv.tenant_id) != identity.tenant_id:
            AUTHZ_FAILURES_TOTAL.labels(reason="conversation_not_found_or_cross_tenant").inc()
            raise AuthorizationError(
                code="CONVERSATION_ACCESS_DENIED",
                message="Conversation not found or access denied.",
            )

        # 2. Conversation active check
        if not conv.is_active or str(conv.status).lower() != "active":
            AUTHZ_FAILURES_TOTAL.labels(reason="conversation_inactive").inc()
            raise AuthorizationError(
                code="CONVERSATION_INACTIVE",
                message="Conversation is inactive or closed.",
            )

        # 3. Conversation ownership or authorized role/group access within tenant
        allowed_roles = tuple(str(r).lower() for r in (conv.allowed_roles or []))
        allowed_groups = tuple(str(g) for g in (conv.allowed_group_ids or []))
        is_owner = str(conv.user_id) == identity.user_id
        has_role_access = bool(allowed_roles and identity.role in allowed_roles)
        has_group_access = bool(allowed_groups and (set(identity.group_ids) & set(allowed_groups)))

        if not (is_owner or has_role_access or has_group_access):
            AUTHZ_FAILURES_TOTAL.labels(reason="conversation_ownership_mismatch").inc()
            raise AuthorizationError(
                code="CONVERSATION_ACCESS_DENIED",
                message="Conversation not found or access denied.",
            )

        # 4. Session existence & strict tenant isolation
        if not sess or str(sess.tenant_id) != identity.tenant_id:
            AUTHZ_FAILURES_TOTAL.labels(reason="session_not_found_or_cross_tenant").inc()
            raise AuthorizationError(
                code="SESSION_INVALID",
                message="Session is invalid or unauthorized.",
            )

        # 5. Session ownership check (a valid session does not grant access to another user)
        if str(sess.user_id) != identity.user_id:
            AUTHZ_FAILURES_TOTAL.labels(reason="session_ownership_mismatch").inc()
            raise AuthorizationError(
                code="SESSION_INVALID",
                message="Session is invalid or unauthorized.",
            )

        # 6. Session revocation & active state
        if sess.is_revoked or not sess.is_active:
            AUTHZ_FAILURES_TOTAL.labels(reason="session_revoked_or_inactive").inc()
            raise AuthorizationError(
                code="SESSION_REVOKED",
                message="Session has been revoked or deactivated.",
            )

        # 7. Session expiration check
        now = datetime.now(timezone.utc)
        if _as_utc(sess.expires_at) <= now:
            AUTHZ_FAILURES_TOTAL.labels(reason="session_expired").inc()
            raise AuthorizationError(
                code="SESSION_EXPIRED",
                message="Session has expired. Please start a new session.",
            )

        # 8. Session-conversation binding check (prevents swapping conversation_id across sessions)
        if not sess.conversation_id or str(sess.conversation_id) != str(conv.id):
            AUTHZ_FAILURES_TOTAL.labels(reason="session_conversation_mismatch").inc()
            raise AuthorizationError(
                code="SESSION_CONVERSATION_MISMATCH",
                message="Session is not associated with the specified conversation.",
            )

        # Update last seen timestamp safely
        try:
            self.repo.touch_session(sess)
        except Exception:
            # Touch failure should not silently mask an otherwise valid request if DB just logged warning,
            # though major DB failures are caught above.
            pass

        return ValidatedConversationContext(
            conversation_id=str(conv.id),
            session_id=str(sess.id),
            owner_user_id=str(conv.user_id),
            tenant_id=str(conv.tenant_id),
            allowed_roles=allowed_roles,
            allowed_group_ids=allowed_groups,
        )
