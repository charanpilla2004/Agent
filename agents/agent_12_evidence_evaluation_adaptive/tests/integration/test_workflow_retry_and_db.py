"""Integration Tests: LangGraph Adaptive Workflow, Loop Guards, Agent 7–12 Handoff & SQLite Persistence."""
from types import SimpleNamespace

from agents.agent_12_evidence_evaluation_adaptive.app.repositories.evaluation_repository import EvaluationRepository
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
    Agent12EvaluateRequest,
    DecompositionComponentInput,
    EvidenceItemInput,
    ExecutionConstraintsInput,
    RetrievalRoundHistoryItem,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import (
    AdaptiveRetrievalStrategy,
    EvaluationDecision,
)
from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService
from agents.agent_12_evidence_evaluation_adaptive.interface import Agent12Interface


def test_retry_loop_prevention_guards():
    svc = EvidenceEvaluationService(persist_to_db=False)

    # 1. Repeated-chunk stagnation (>= 80% overlap across rounds)
    req_stag = Agent12EvaluateRequest(
        request_id="REQ-LOOP-1",
        tenant_id="TENANT-A",
        original_query="What is our parental leave cap and sabbatical notice?",
        retrieved_evidence=[
            EvidenceItemInput(chunk_id="C1", document_id="D1", tenant_id="TENANT-A", chunk_text="Unrelated header text", reranking_score=0.2),
            EvidenceItemInput(chunk_id="C2", document_id="D1", tenant_id="TENANT-A", chunk_text="Unrelated footer text", reranking_score=0.2),
        ],
        retrieval_round=2,
        retrieval_history=[
            RetrievalRoundHistoryItem(
                round_number=1,
                chunk_ids=["C1", "C2"],
                query_hashes=["h1"],
                coverage_score=0.0,
                relevance_score=0.2,
            )
        ],
        execution_constraints=ExecutionConstraintsInput(max_retrieval_rounds=3, max_repeated_chunk_ratio=0.80),
    )
    resp_stag = svc.evaluate(req_stag)
    assert resp_stag.decision == EvaluationDecision.ABSTAIN
    assert resp_stag.adaptive_action.should_retry is False
    assert "Repeated-chunk stagnation" in (resp_stag.adaptive_action.stop_reason or "")

    # 2. Max retrieval rounds stops loop cleanly
    req_maxr = Agent12EvaluateRequest(
        request_id="REQ-LOOP-2",
        tenant_id="TENANT-A",
        original_query="What is the leave policy?",
        retrieved_evidence=[],
        retrieval_round=3,
        execution_constraints=ExecutionConstraintsInput(max_retrieval_rounds=3),
    )
    resp_maxr = svc.evaluate(req_maxr)
    assert resp_maxr.decision == EvaluationDecision.ABSTAIN
    assert "Max retrieval rounds" in (resp_maxr.adaptive_action.stop_reason or "")


def test_partial_answer_eligibility_when_retries_exhausted():
    svc = EvidenceEvaluationService(persist_to_db=False)
    req = Agent12EvaluateRequest(
        request_id="REQ-PARTIAL-1",
        tenant_id="TENANT-A",
        original_query="What is the leave policy and bonus structure?",
        query_decomposition=[
            DecompositionComponentInput(component_id="P1", question_text="What is the leave policy?", criticality="required", keywords=["leave", "policy"]),
            DecompositionComponentInput(component_id="P2", question_text="What is the bonus structure?", criticality="required", keywords=["bonus", "structure"]),
        ],
        retrieved_evidence=[
            EvidenceItemInput(
                chunk_id="C-P1",
                document_id="DOC-HR-1",
                tenant_id="TENANT-A",
                chunk_text="Our leave policy provides 20 days of annual paid leave and 10 sick days.",
                reranking_score=0.90,
                document_type="OFFICIAL_POLICY",
                approval_status="APPROVED",
                effective_from="2025-01-01T00:00:00Z",
            )
        ],
        retrieval_round=3,
        execution_constraints=ExecutionConstraintsInput(max_retrieval_rounds=3, allow_partial_answer=True),
    )
    resp = svc.evaluate(req)
    assert resp.decision == EvaluationDecision.PARTIAL_GENERATION
    assert resp.abstention.partial_allowed is True
    assert resp.abstention.abstain is False
    assert len(resp.abstention.missing_questions) == 1
    assert len(resp.selected_evidence) == 1


def test_sqlite_idempotent_persistence_and_checkpoint_lookup(isolated_db_session):
    svc = EvidenceEvaluationService(persist_to_db=True)
    req = Agent12EvaluateRequest(
        request_id="REQ-DB-1",
        tenant_id="TENANT-DB",
        user_id="USER-1",
        conversation_id="CONV-1",
        checkpoint_id="CKPT-DB-1",
        original_query="What is our travel reimbursement cap?",
        retrieved_evidence=[
            EvidenceItemInput(
                chunk_id="C-DB-1",
                document_id="DOC-FIN-1",
                tenant_id="TENANT-DB",
                chunk_text="Travel reimbursement cap is INR 8,000 per day with official receipts.",
                reranking_score=0.89,
                document_type="OFFICIAL_POLICY",
                approval_status="APPROVED",
            )
        ],
    )
    resp1 = svc.evaluate(req, db_session=isolated_db_session)
    resp2 = svc.evaluate(req, db_session=isolated_db_session)

    rows = EvaluationRepository.get_by_request(
        tenant_id="TENANT-DB",
        request_id="REQ-DB-1",
        db_session=isolated_db_session,
    )
    assert len(rows) == 1
    assert rows[0].evaluation_id == resp1.evaluation_id
    assert rows[0].decision == resp2.decision.value

    ckpt = EvaluationRepository.get_checkpoint_state(
        tenant_id="TENANT-DB",
        checkpoint_id="CKPT-DB-1",
        db_session=isolated_db_session,
    )
    assert ckpt is not None
    assert ckpt["checkpoint_id"] == "CKPT-DB-1"


def test_agent12_interface_from_upstream_agent11_mock(isolated_db_session):
    validated_query = SimpleNamespace(
        request_id="REQ-INT-1",
        tenant_id="TENANT-INT",
        user_id="U-1",
        conversation_id="C-1",
        trace_id="trace-int-1",
        normalized_query="What is section 7.2 notice period?",
        original_query="What is section 7.2 notice period?",
        user_roles=["user"],
    )
    rerank_cand = SimpleNamespace(
        chunk_id="CK-INT-1",
        parent_chunk_id=None,
        document_id="DOC-INT-1",
        tenant_id="TENANT-INT",
        text="Section 7.2 notice period is 60 days for permanent employees.",
        original_scores=SimpleNamespace(dense_score=0.85, sparse_score=4.2, fusion_score=0.88),
        reranking=SimpleNamespace(normalized_score=0.91, raw_score=2.4),
        retrieval_sources=["dense", "sparse"],
        query_ids=["Q-1"],
        subquestion_ids=[],
        metadata={"document_type": "OFFICIAL_POLICY", "approval_status": "APPROVED", "page_number": 4},
    )
    rerank_resp = SimpleNamespace(results=[rerank_cand])

    svc = EvidenceEvaluationService(persist_to_db=True)
    resp = Agent12Interface.evaluate_from_upstream(
        validated_query=validated_query,
        rerank_response=rerank_resp,
        db_session=isolated_db_session,
        service=svc,
    )
    assert resp.tenant_id == "TENANT-INT"
    assert resp.decision == EvaluationDecision.PASS_TO_GENERATION
    assert resp.adaptive_action.strategy == AdaptiveRetrievalStrategy.NONE
