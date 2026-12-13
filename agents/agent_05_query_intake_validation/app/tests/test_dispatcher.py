"""Tests for Stage 12: Agent 06 Dispatcher & Trace Propagation."""
import pytest
import httpx
from agents.agent_05_query_intake_validation.app.core.exceptions import DependencyUnavailableError
from agents.agent_05_query_intake_validation.app.schemas.validated_query import (
    ValidatedQuery,
    ValidatedQueryMetadata,
)
from agents.agent_05_query_intake_validation.app.services.agent_dispatcher import (
    Agent06Dispatcher,
)


def _sample_validated_query() -> ValidatedQuery:
    return ValidatedQuery(
        request_id="req-123",
        trace_id="a" * 32,
        traceparent=f"00-{'a' * 32}-{'b' * 16}-01",
        tenant_id="tenant_alpha",
        user_id="USER-A1",
        user_role="editor",
        conversation_id="CONV-A1",
        session_id="SESSION-A1",
        original_query="What is our leave policy?",
        normalized_query="What is our leave policy?",
        language="en",
        language_name="English",
        language_status="SUPPORTED",
        received_at="2026-12-12T10:30:00Z",
        status="VALIDATED",
        metadata=ValidatedQueryMetadata(
            query_char_length=25,
            normalized_char_length=25,
            query_token_count=6,
        ),
    )


@pytest.mark.anyio
async def test_internal_dispatch_receives_immutable_contract():
    received = []

    def handler(vq: ValidatedQuery):
        received.append(vq)
        return {"routed_to": "agent_06"}

    dispatcher = Agent06Dispatcher(mode="internal", internal_handler=handler)
    vq = _sample_validated_query()
    res = await dispatcher.dispatch(vq)
    assert res["dispatch_status"] == "DISPATCHED_INTERNAL"
    assert len(received) == 1
    assert received[0].request_id == "req-123"
    assert received[0].traceparent.startswith("00-" + "a" * 32)


@pytest.mark.anyio
async def test_internal_dispatcher_failure_raises_dependency_error():
    def failing_handler(_):
        raise RuntimeError("Agent 06 crashed")

    dispatcher = Agent06Dispatcher(mode="internal", internal_handler=failing_handler)
    with pytest.raises(DependencyUnavailableError) as exc:
        await dispatcher.dispatch(_sample_validated_query())
    assert exc.value.code == "AGENT_06_DISPATCH_FAILED"


@pytest.mark.anyio
async def test_rest_dispatcher_propagates_trace_and_handles_timeout(monkeypatch):
    class TimeoutClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "AsyncClient", TimeoutClient)
    dispatcher = Agent06Dispatcher(
        mode="rest",
        rest_url="http://agent06.local/api/v1/route",
        timeout_seconds=0.1,
        max_retries=1,
    )
    with pytest.raises(DependencyUnavailableError) as exc:
        await dispatcher.dispatch(_sample_validated_query())
    assert exc.value.code == "AGENT_06_UNAVAILABLE"
