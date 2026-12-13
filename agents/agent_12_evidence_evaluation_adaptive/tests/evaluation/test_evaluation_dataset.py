"""Evaluation Benchmark Suite: Decision Accuracy, False-Pass Rate (0%), Contradiction Recall & Latency."""
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import (
    Agent12EvaluateRequest,
    DecompositionComponentInput,
    EvidenceItemInput,
    ExecutionConstraintsInput,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import EvaluationDecision
from agents.agent_12_evidence_evaluation_adaptive.app.services.evaluation_service import EvidenceEvaluationService


EVALUATION_DATASET = [
    {
        "name": "pass_official_policy",
        "expected": {EvaluationDecision.PASS_TO_GENERATION},
        "request": Agent12EvaluateRequest(
            request_id="EVAL-1",
            tenant_id="T-EVAL",
            original_query="What is the maternity leave duration?",
            retrieved_evidence=[
                EvidenceItemInput(
                    chunk_id="E1",
                    document_id="D1",
                    tenant_id="T-EVAL",
                    chunk_text="Employees are entitled to 26 weeks maternity leave.",
                    reranking_score=0.92,
                    document_type="OFFICIAL_POLICY",
                    approval_status="APPROVED",
                )
            ],
        ),
    },
    {
        "name": "reject_cross_tenant",
        "expected": {EvaluationDecision.REJECT_UNAUTHORIZED},
        "request": Agent12EvaluateRequest(
            request_id="EVAL-2",
            tenant_id="T-EVAL",
            original_query="What is the maternity leave duration?",
            retrieved_evidence=[
                EvidenceItemInput(
                    chunk_id="E2",
                    document_id="D2",
                    tenant_id="T-OTHER",
                    chunk_text="Employees are entitled to 26 weeks maternity leave.",
                    reranking_score=0.92,
                )
            ],
        ),
    },
    {
        "name": "escalate_unresolved_conflict",
        "expected": {EvaluationDecision.ESCALATE},
        "request": Agent12EvaluateRequest(
            request_id="EVAL-3",
            tenant_id="T-EVAL",
            original_query="What is the notice period?",
            retrieved_evidence=[
                EvidenceItemInput(
                    chunk_id="E3A",
                    document_id="D3A",
                    tenant_id="T-EVAL",
                    chunk_text="Notice period is 30 days.",
                    reranking_score=0.88,
                    document_type="OFFICIAL_POLICY",
                    approval_status="APPROVED",
                ),
                EvidenceItemInput(
                    chunk_id="E3B",
                    document_id="D3B",
                    tenant_id="T-EVAL",
                    chunk_text="Notice period is 90 days.",
                    reranking_score=0.87,
                    document_type="OFFICIAL_POLICY",
                    approval_status="APPROVED",
                ),
            ],
            retrieval_round=3,
        ),
    },
    {
        "name": "abstain_empty_on_final_round",
        "expected": {EvaluationDecision.ABSTAIN},
        "request": Agent12EvaluateRequest(
            request_id="EVAL-4",
            tenant_id="T-EVAL",
            original_query="What is our stock vesting schedule?",
            retrieved_evidence=[],
            retrieval_round=3,
        ),
    },
    {
        "name": "block_missing_critical_component",
        "expected": {EvaluationDecision.ADAPTIVE_RETRIEVE_MORE, EvaluationDecision.PARTIAL_GENERATION, EvaluationDecision.ABSTAIN},
        "request": Agent12EvaluateRequest(
            request_id="EVAL-5",
            tenant_id="T-EVAL",
            original_query="What is the maternity leave duration and salary advance policy?",
            query_decomposition=[
                DecompositionComponentInput(component_id="C1", question_text="What is maternity leave duration?", criticality="critical", keywords=["maternity"]),
                DecompositionComponentInput(component_id="C2", question_text="What is salary advance policy?", criticality="required", keywords=["salary", "advance"]),
            ],
            retrieved_evidence=[
                EvidenceItemInput(
                    chunk_id="E5",
                    document_id="D5",
                    tenant_id="T-EVAL",
                    chunk_text="Salary advance is capped at 1 month basic pay.",
                    reranking_score=0.86,
                    document_type="OFFICIAL_POLICY",
                    approval_status="APPROVED",
                )
            ],
            retrieval_round=3,
            execution_constraints=ExecutionConstraintsInput(max_retrieval_rounds=3, allow_partial_answer=False),
        ),
    },
]


def test_benchmark_evaluation_dataset_zero_false_passes():
    svc = EvidenceEvaluationService(persist_to_db=False)
    correct = 0
    false_passes = 0

    for case in EVALUATION_DATASET:
        resp = svc.evaluate(case["request"])
        if resp.decision in case["expected"]:
            correct += 1
        elif resp.decision == EvaluationDecision.PASS_TO_GENERATION:
            false_passes += 1
        assert resp.metrics.latency_ms < 2000.0

    accuracy = correct / len(EVALUATION_DATASET)
    assert false_passes == 0
    assert accuracy == 1.0
