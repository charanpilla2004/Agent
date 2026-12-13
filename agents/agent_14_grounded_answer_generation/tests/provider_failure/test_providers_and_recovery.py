"""Provider Abstraction, Retry, Timeout, Circuit Breaker, Residency & Failure Recovery Tests."""
import asyncio

from agents.agent_14_grounded_answer_generation.app.exceptions import (
    Agent14ProviderAuthError,
    Agent14RateLimitError,
    Agent14TimeoutError,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
    GenerationConfigInput,
)
from agents.agent_14_grounded_answer_generation.app.models.response_models import GenerationStatus
from agents.agent_14_grounded_answer_generation.app.providers.provider_factory import ProviderFactory
from agents.agent_14_grounded_answer_generation.app.services.generation_service import (
    GroundedGenerationService,
)
from agents.agent_14_grounded_answer_generation.tests.conftest import MockAsyncProvider


def _base_req(*, provider: str = "gemini", allowed: list[str] | None = None, local_only: bool = False) -> Agent14GenerateRequest:
    return Agent14GenerateRequest(
        request_id="REQ-PROV-1",
        tenant_id="T-PROV",
        original_query="What is the payment deadline?",
        context_package_id="CTX-1",
        evidence=[
            ContextEvidenceItemInput(
                chunk_id="C1",
                document_id="D1",
                document_name="ap.pdf",
                page=1,
                document_version=1,
                tenant_id="T-PROV",
                text="Vendor invoices must be paid within 30 days.",
            )
        ],
        generation_config=GenerationConfigInput(
            provider=provider,
            allowed_providers=allowed,
            local_only_residency=local_only,
            max_retries=2,
        ),
    )


def test_transient_rate_limit_retries_and_fallback_recovery():
    factory = ProviderFactory()
    # Primary hits transient 429 twice then would fail; secondary openai succeeds
    primary_calls = 0

    def _primary_handler(_msgs, call_no):
        nonlocal primary_calls
        primary_calls = call_no
        raise Agent14RateLimitError("429 Too Many Requests")

    def _fallback_handler(_msgs, _call_no):
        return {
            "answer": "Vendor invoices must be paid within 30 days [C1].",
            "status": "ANSWERED",
            "claims": [{"claim_id": "CLM-001", "text": "Vendor invoices must be paid within 30 days.", "citations": ["C1"]}],
            "limitations": [],
        }

    factory.register_provider("gemini", MockAsyncProvider(name="gemini", handler=_primary_handler))
    factory.register_provider("openai", MockAsyncProvider(name="openai", handler=_fallback_handler))

    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    resp = asyncio.run(svc.generate(_base_req(provider="gemini", allowed=["gemini", "openai"]), verified_tenant_id="T-PROV"))
    assert resp.status == GenerationStatus.ANSWERED
    assert primary_calls == 3  # 1 initial + 2 transient retries
    assert resp.generation_metadata["fallback_used"] is True
    assert resp.model_metadata.provider == "openai"


def test_permanent_auth_error_not_retried_and_local_residency_blocks_cloud_fallback():
    factory = ProviderFactory()
    auth_calls = 0

    def _auth_fail(_msgs, call_no):
        nonlocal auth_calls
        auth_calls = call_no
        raise Agent14ProviderAuthError("Invalid API key")

    factory.register_provider("gemini", MockAsyncProvider(name="gemini", handler=_auth_fail))
    factory.register_provider("openai", MockAsyncProvider(name="openai"))
    factory.register_provider("ollama", MockAsyncProvider(name="ollama", local_only=True, residency="local"))

    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    # 1. Invalid API key fails immediately without retrying on gemini, only allowed gemini -> GENERATION_FAILED
    resp_fail = asyncio.run(svc.generate(_base_req(provider="gemini", allowed=["gemini"]), verified_tenant_id="T-PROV"))
    assert auth_calls == 1
    assert resp_fail.status == GenerationStatus.GENERATION_FAILED

    # 2. Local residency blocks all cloud providers cleanly
    factory.register_provider("gemini", MockAsyncProvider(name="gemini"))
    resp_local_only = asyncio.run(
        svc.generate(_base_req(provider="gemini", allowed=["gemini", "openai"], local_only=True), verified_tenant_id="T-PROV")
    )
    assert resp_local_only.status == GenerationStatus.GENERATION_FAILED
    assert "residency" in resp_local_only.limitations[0].lower()


def test_timeout_and_structured_json_bounded_repair():
    factory = ProviderFactory()

    def _timeout_handler(_msgs, _c):
        raise Agent14TimeoutError("Timed out")

    # Fallback returns malformed JSON first, then valid repaired JSON on repair_attempt=1!
    def _repair_handler(msgs, call_no):
        if call_no == 1:
            return "NOT VALID JSON OUTPUT"
        return {
            "answer": "Vendor invoices must be paid within 30 days [C1].",
            "status": "ANSWERED",
            "claims": [{"claim_id": "CLM-001", "text": "Vendor invoices must be paid within 30 days.", "citations": ["C1"]}],
            "limitations": [],
        }

    factory.register_provider("gemini", MockAsyncProvider(name="gemini", handler=_timeout_handler))
    factory.register_provider("openai", MockAsyncProvider(name="openai", handler=_repair_handler))

    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    resp = asyncio.run(svc.generate(_base_req(provider="gemini", allowed=["gemini", "openai"]), verified_tenant_id="T-PROV"))
    assert resp.status == GenerationStatus.ANSWERED
    assert resp.generation_metadata["repair_attempts"] == 1
