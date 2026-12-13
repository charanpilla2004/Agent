"""Integration tests for QueryIntakeService orchestrating all 12 stages."""
from datetime import datetime, timezone
import pytest

from database.models import ChatRequestModel
from agents.agent_05_query_intake_validation.app.core.exceptions import DependencyUnavailableError
from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.services.agent_dispatcher import (
    Agent06Dispatcher,
)
from agents.agent_05_query_intake_validation.app.services.intake_service import (
    QueryIntakeService,
)
from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
    InMemorySlidingWindowBackend,
    RateLimitService,
)


@pytest.mark.anyio
async def test_intake_persists_metadata_and_preserves_original_and_normalized(isolated_db):
    session, _ = isolated_db
    dispatched = []
    service = QueryIntakeService(
        db_session=session,
        rate_limiter=RateLimitService(backend=None, fallback_backend=InMemorySlidingWindowBackend()),
        dispatcher=Agent06Dispatcher(mode="internal", internal_handler=lambda vq: dispatched.append(vq) or {"ok": True}),
    )
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")
    raw_msg = "  What   is   Cafe\u0301   leave policy?  "

    resp, _ = await service.process_chat_message(
        raw_payload={"conversation_id": "CONV-A1", "session_id": "SESSION-A1", "message": raw_msg},
        identity=alice,
        request_id="req-test-001",
        trace_id="c" * 32,
        traceparent=f"00-{'c' * 32}-{'d' * 16}-01",
        correlation_id="req-test-001",
        client_ip="127.0.0.1",
        received_at=datetime.now(timezone.utc),
        idempotency_key="idem-001",
    )

    assert resp.original_query == raw_msg
    assert resp.normalized_query == "What is Café leave policy?"
    assert resp.tenant_id == "tenant_alpha"
    assert resp.user_id == "USER-A1"
    assert resp.language == "en"
    assert resp.language_status == "SUPPORTED"
    assert resp.status == "VALIDATED"
    assert len(dispatched) == 1

    row = session.query(ChatRequestModel).filter_by(request_id="req-test-001").first()
    assert row is not None
    assert row.status == "VALIDATED"
    assert row.trace_id == "c" * 32
    assert row.original_query == raw_msg
    assert row.normalized_query == "What is Café leave policy?"


@pytest.mark.anyio
async def test_dispatcher_failure_surfaces_error_and_does_not_call_agent4(isolated_db, monkeypatch):
    session, _ = isolated_db

    # Ensure Agent 4 is never touched during Agent 5 execution
    import agents.agent_04_indexing_embedding.interface as a4_iface

    def forbid_agent4(*args, **kwargs):
        raise AssertionError("Agent 5 must NEVER invoke Agent 4!")

    monkeypatch.setattr(a4_iface.Agent04Interface, "index_chunks", staticmethod(forbid_agent4))
    monkeypatch.setattr(a4_iface.Agent04Interface, "search_vectors", classmethod(lambda cls, *a, **kw: forbid_agent4()))

    service = QueryIntakeService(
        db_session=session,
        rate_limiter=RateLimitService(backend=None, fallback_backend=InMemorySlidingWindowBackend()),
        dispatcher=Agent06Dispatcher(
            mode="internal",
            internal_handler=lambda _: (_ for _ in ()).throw(RuntimeError("downstream down")),
        ),
    )
    alice = AuthenticatedIdentity(user_id="USER-A1", tenant_id="tenant_alpha", role="editor")

    with pytest.raises(DependencyUnavailableError) as exc:
        await service.process_chat_message(
            raw_payload={"conversation_id": "CONV-A1", "session_id": "SESSION-A1", "message": "What is leave policy?"},
            identity=alice,
            request_id="req-fail-disp",
            trace_id="e" * 32,
            traceparent=f"00-{'e' * 32}-{'f' * 16}-01",
            correlation_id="req-fail-disp",
            client_ip="127.0.0.1",
            received_at=datetime.now(timezone.utc),
        )
    assert exc.value.code == "AGENT_06_DISPATCH_FAILED"
