"""Tests for Stage 3: Fail-Closed Conversation, Session, Ownership & Cross-Tenant Validation."""
import pytest
from agents.agent_05_query_intake_validation.app.core.exceptions import (
    AuthorizationError,
    DependencyUnavailableError,
)
from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.repositories.conversation_repository import (
    ConversationRepository,
)
from agents.agent_05_query_intake_validation.app.services.conversation_validation import (
    ConversationValidationService,
)


def test_valid_owned_conversation_and_session(isolated_db):
    session, _ = isolated_db
    svc = ConversationValidationService(ConversationRepository(session))
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")
    ctx = svc.validate(alice, "CONV-A1", "SESSION-A1")
    assert ctx.conversation_id == "CONV-A1"
    assert ctx.session_id == "SESSION-A1"
    assert ctx.tenant_id == "tenant_alpha"


def test_unknown_conversation_rejected(isolated_db):
    session, _ = isolated_db
    svc = ConversationValidationService(ConversationRepository(session))
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")
    with pytest.raises(AuthorizationError) as exc:
        svc.validate(alice, "CONV-NONEXISTENT", "SESSION-A1")
    assert exc.value.code == "CONVERSATION_ACCESS_DENIED"


def test_cross_user_conversation_access_denied(isolated_db):
    session, _ = isolated_db
    svc = ConversationValidationService(ConversationRepository(session))
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")
    with pytest.raises(AuthorizationError) as exc:
        svc.validate(alice, "CONV-A2", "SESSION-A1")
    assert exc.value.code == "CONVERSATION_ACCESS_DENIED"


def test_cross_tenant_conversation_does_not_leak_existence(isolated_db):
    session, _ = isolated_db
    svc = ConversationValidationService(ConversationRepository(session))
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")

    with pytest.raises(AuthorizationError) as cross_tenant_exc:
        svc.validate(alice, "CONV-B1", "SESSION-A1")

    with pytest.raises(AuthorizationError) as unknown_exc:
        svc.validate(alice, "CONV-UNKNOWN-999", "SESSION-A1")

    assert cross_tenant_exc.value.code == unknown_exc.value.code
    assert cross_tenant_exc.value.message == unknown_exc.value.message


def test_session_cannot_access_other_users_conversation(isolated_db):
    session, _ = isolated_db
    svc = ConversationValidationService(ConversationRepository(session))
    bob = AuthenticatedIdentity(user_id="USER-A2", tenant_id="tenant_alpha", role="viewer")
    with pytest.raises(AuthorizationError):
        svc.validate(bob, "CONV-A1", "SESSION-A2")


def test_session_conversation_mismatch_rejected(isolated_db):
    session, _ = isolated_db
    svc = ConversationValidationService(ConversationRepository(session))
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")
    with pytest.raises(AuthorizationError) as exc:
        svc.validate(alice, "CONV-A1-OTHER", "SESSION-A1")
    assert exc.value.code == "SESSION_CONVERSATION_MISMATCH"


def test_expired_and_revoked_and_closed_rejected(isolated_db):
    session, _ = isolated_db
    svc = ConversationValidationService(ConversationRepository(session))
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")

    with pytest.raises(AuthorizationError) as exp_exc:
        svc.validate(alice, "CONV-A1", "SESSION-A1-EXPIRED")
    assert exp_exc.value.code == "SESSION_EXPIRED"

    with pytest.raises(AuthorizationError) as rev_exc:
        svc.validate(alice, "CONV-A1", "SESSION-A1-REVOKED")
    assert rev_exc.value.code == "SESSION_REVOKED"

    with pytest.raises(AuthorizationError) as closed_exc:
        svc.validate(alice, "CONV-A1-CLOSED", "SESSION-A1")
    assert closed_exc.value.code == "CONVERSATION_INACTIVE"


def test_db_failure_fails_closed():
    class BrokenRepo:
        def get_conversation_by_id(self, _):
            raise RuntimeError("DB down")

        def get_session_by_id(self, _):
            raise RuntimeError("DB down")

    svc = ConversationValidationService(BrokenRepo())
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")
    with pytest.raises(DependencyUnavailableError) as exc:
        svc.validate(alice, "CONV-A1", "SESSION-A1")
    assert exc.value.code == "CONVERSATION_STORE_UNAVAILABLE"
