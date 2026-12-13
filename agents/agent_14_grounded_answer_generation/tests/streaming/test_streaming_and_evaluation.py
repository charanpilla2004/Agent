"""SSE Streaming, Cancellation, Concurrency & Golden Evaluation Benchmark Suite for Agent 14."""
import asyncio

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


def test_sse_validated_streaming_and_cancellation():
    factory = ProviderFactory()
    factory.register_provider(
        "gemini",
        MockAsyncProvider(
            name="gemini",
            handler=lambda _m, _c: {
                "answer": "Annual leave is 20 days per year [C1].",
                "status": "ANSWERED",
                "claims": [{"claim_id": "CLM-1", "text": "Annual leave is 20 days per year.", "citations": ["C1"]}],
                "limitations": [],
            },
        ),
    )
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)
    req = Agent14GenerateRequest(
        request_id="REQ-STR-1",
        tenant_id="T-STR",
        original_query="What is annual leave?",
        context_package_id="CTX-STR-1",
        evidence=[ContextEvidenceItemInput(chunk_id="C1", document_id="D1", tenant_id="T-STR", text="Annual leave is 20 days per year.")],
        generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"], streaming=True, validated_streaming=True),
    )

    async def _collect(cancel_early: bool = False):
        evts = []
        ce = asyncio.Event()
        if cancel_early:
            ce.set()
        async for e in svc.generate_stream(req, verified_tenant_id="T-STR", cancel_event=ce):
            evts.append(e)
        return evts

    completed_evts = asyncio.run(_collect(cancel_early=False))
    joined = "\n".join(completed_evts)
    assert "event: generation_started" in joined
    assert "event: validation_completed" in joined
    assert "event: citation" in joined
    assert "event: generation_completed" in joined

    cancelled_evts = asyncio.run(_collect(cancel_early=True))
    assert any("generation_cancelled" in e for e in cancelled_evts)
    assert not any("generation_completed" in e for e in cancelled_evts)


def test_concurrent_generation_and_golden_evaluation_dataset():
    factory = ProviderFactory()

    def _dynamic_mock(msgs, _c):
        full = "\n".join(m.content for m in msgs)
        if "REQ-EV-ABSTAIN" in full:
            return {"answer": "Insufficient", "status": "INSUFFICIENT_EVIDENCE", "claims": []}
        if "REQ-EV-FAKE" in full:
            return {
                "answer": "Reimbursement is USD 9999 [C1].",
                "status": "ANSWERED",
                "claims": [{"claim_id": "CLM-BAD", "text": "Reimbursement is USD 9999.", "citations": ["C1"]}],
            }
        return {
            "answer": "Reimbursement cap is USD 500 per trip [C1].",
            "status": "ANSWERED",
            "claims": [{"claim_id": "CLM-1", "text": "Reimbursement cap is USD 500 per trip.", "citations": ["C1"]}],
        }

    factory.register_provider("gemini", MockAsyncProvider(name="gemini", handler=_dynamic_mock))
    svc = GroundedGenerationService(factory=factory, persist_to_db=False)

    golden_cases = [
        ("REQ-EV-1", "READY_FOR_GENERATION", [ContextEvidenceItemInput(chunk_id="C1", document_id="D1", tenant_id="T-EV", text="Reimbursement cap is USD 500 per trip.")], GenerationStatus.ANSWERED),
        ("REQ-EV-ABSTAIN", "INSUFFICIENT_EVIDENCE", [], GenerationStatus.INSUFFICIENT_EVIDENCE),
        ("REQ-EV-FAKE", "READY_FOR_GENERATION", [ContextEvidenceItemInput(chunk_id="C1", document_id="D1", tenant_id="T-EV", text="Reimbursement cap is USD 500 per trip.")], GenerationStatus.INSUFFICIENT_EVIDENCE),
    ]

    async def _run_concurrent():
        tasks = [
            svc.generate(
                Agent14GenerateRequest(
                    request_id=rid,
                    tenant_id="T-EV",
                    original_query="What is travel cap?",
                    evidence_status=ev_stat,
                    context_package_id=f"CTX-{rid}",
                    evidence=evs,
                    generation_config=GenerationConfigInput(provider="gemini", allowed_providers=["gemini"]),
                ),
                verified_tenant_id="T-EV",
            )
            for rid, ev_stat, evs, _ in golden_cases
        ]
        return await asyncio.gather(*tasks)

    results = asyncio.run(_run_concurrent())
    accepted_citation_covs = []
    for res, (_, _, _, expected) in zip(results, golden_cases):
        assert res.status == expected
        if res.status == GenerationStatus.ANSWERED:
            accepted_citation_covs.append(res.validation_results.citation_coverage_ratio)
            assert res.validation_results.unsupported_claims == []

    assert accepted_citation_covs and all(c == 1.0 for c in accepted_citation_covs)
