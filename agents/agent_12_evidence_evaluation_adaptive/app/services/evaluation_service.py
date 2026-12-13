"""End-to-End Agent 12 Evidence Evaluation & Adaptive Retrieval Orchestration Service."""
import time
import uuid
from typing import Any, Optional
from sqlalchemy.orm import Session

from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.graph.workflow import Agent12GraphNodes, build_agent12_workflow
from agents.agent_12_evidence_evaluation_adaptive.app.monitoring.logger import log_evaluation_audit
from agents.agent_12_evidence_evaluation_adaptive.app.monitoring.metrics import metrics_recorder
from agents.agent_12_evidence_evaluation_adaptive.app.monitoring.tracing import resolve_trace_id, start_otel_span
from agents.agent_12_evidence_evaluation_adaptive.app.repositories.evaluation_repository import EvaluationRepository
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import Agent12EvaluateRequest
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import (
    Agent12EvaluateResponse,
    EvaluationMetricsSummary,
)
from agents.agent_12_evidence_evaluation_adaptive.app.services.contradiction_detector import ContradictionDetector
from agents.agent_12_evidence_evaluation_adaptive.app.services.evidence_preprocessor import EvidencePreprocessor
from agents.agent_12_evidence_evaluation_adaptive.app.services.llm_judge_client import Agent12LLMJudge
from agents.agent_12_evidence_evaluation_adaptive.app.services.redundancy_detector import RedundancyDetector
from agents.agent_12_evidence_evaluation_adaptive.app.services.relevance_evaluator import RelevanceEvaluator


class EvidenceEvaluationService:
    """Thread-safe evaluation service executing Agent 12's LangGraph workflow with persistence & telemetry."""

    def __init__(
        self,
        *,
        embedder: Optional[Any] = None,
        llm_judge: Optional[Agent12LLMJudge] = None,
        cross_encoder_runner: Optional[Any] = None,
        persist_to_db: bool = True,
    ) -> None:
        self.persist_to_db = persist_to_db
        judge = llm_judge or Agent12LLMJudge()
        self.nodes = Agent12GraphNodes(
            preprocessor=EvidencePreprocessor(),
            relevance_evaluator=RelevanceEvaluator(
                embedder=embedder,
                llm_judge=judge,
                cross_encoder_runner=cross_encoder_runner,
            ),
            redundancy_detector=RedundancyDetector(embedder=embedder),
            contradiction_detector=ContradictionDetector(llm_judge=judge),
        )
        self.workflow = build_agent12_workflow(self.nodes)

    def evaluate(
        self,
        request: Agent12EvaluateRequest,
        *,
        verified_tenant_id: Optional[str] = None,
        validated_query_obj: Optional[Any] = None,
        routing_plan_obj: Optional[Any] = None,
        db_session: Optional[Session] = None,
        persist: Optional[bool] = None,
    ) -> Agent12EvaluateResponse:
        t0 = time.perf_counter()
        trace_id = resolve_trace_id(request.trace_id)
        eval_id = f"EVAL-{uuid.uuid4().hex[:12].upper()}"
        ckpt_id = request.checkpoint_id or f"CKPT-{request.request_id}-R{request.retrieval_round}"

        with start_otel_span(
            "agent_12.evidence_evaluation",
            attributes={
                "request_id": request.request_id,
                "tenant_id": request.tenant_id,
                "retrieval_round": request.retrieval_round,
                "evidence_count": len(request.retrieved_evidence),
            },
        ):
            final_state = self.workflow.invoke(
                {
                    "request": request,
                    "verified_tenant_id": verified_tenant_id,
                    "evaluation_id": eval_id,
                    "trace_id": trace_id,
                    "checkpoint_id": ckpt_id,
                    "validated_query_obj": validated_query_obj,
                    "routing_plan_obj": routing_plan_obj,
                    "audit_trail": [],
                    "node_timings_ms": {},
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        retry_guard = final_state["retry_guard"]
        usable_chunks = list(final_state.get("usable_chunks") or [])
        invalid_chunks = list(final_state.get("invalid_chunks") or [])
        sec_ids = list(final_state.get("security_blocked_ids") or [])
        selected = list(final_state.get("selected_evidence") or [])
        action = final_state["adaptive_action"]
        sufficiency = final_state["sufficiency_breakdown"]
        contradictions = final_state["contradiction_summary"]

        metrics_summary = EvaluationMetricsSummary(
            input_evidence_count=len(request.retrieved_evidence),
            valid_evidence_count=len(usable_chunks),
            invalid_evidence_count=len(invalid_chunks),
            selected_evidence_count=len(selected),
            rejected_security_count=len(sec_ids),
            repeated_chunk_ratio=retry_guard.repeated_chunk_ratio,
            reformulations_used=len(action.reformulated_queries),
            latency_ms=latency_ms,
            node_timings_ms=dict(final_state.get("node_timings_ms") or {}),
        )

        resp = Agent12EvaluateResponse(
            schema_version=settings.SCHEMA_VERSION,
            agent_id=settings.AGENT_ID,
            evaluation_id=eval_id,
            request_id=request.request_id,
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            trace_id=trace_id,
            checkpoint_id=ckpt_id,
            retrieval_round=request.retrieval_round,
            status=final_state["status"],
            decision=final_state["decision"],
            crag_label=sufficiency.crag_label,
            reflection_signals=final_state["reflection_signals"],
            sufficiency=sufficiency,
            relevance=final_state["relevance_summary"],
            coverage=final_state["coverage_summary"],
            redundancy=final_state["redundancy_summary"],
            contradictions=contradictions,
            authority=final_state["authority_summary"],
            freshness=final_state["freshness_summary"],
            adaptive_action=action,
            abstention=final_state["abstention_guidance"],
            selected_evidence=selected,
            rejected_evidence_ids=list(final_state.get("rejected_evidence_ids") or []),
            audit_trail=list(final_state.get("audit_trail") or []),
            metrics=metrics_summary,
            policy_version=final_state["policy"].policy_version,
        )

        should_persist = self.persist_to_db if persist is None else persist
        if should_persist:
            try:
                ckpt_snapshot = {
                    "checkpoint_id": ckpt_id,
                    "retrieval_round": request.retrieval_round,
                    "decision": resp.decision.value,
                    "coverage_score": resp.coverage.weighted_coverage,
                    "relevance_score": resp.relevance.aggregate_relevance_score,
                    "sufficiency_score": resp.sufficiency.overall_score,
                    "missing_components": list(resp.coverage.missing_question_texts),
                }
                EvaluationRepository.save_evaluation(
                    response=resp,
                    evidence_ids=[e.chunk_id for e in request.retrieved_evidence],
                    retry_history=[h.model_dump() for h in request.retrieval_history],
                    checkpoint_state=ckpt_snapshot,
                    db_session=db_session,
                )
            except Exception:
                # Non-fatal persistence fallback unless DB explicitly invoked in repository tests
                pass

        metrics_recorder.record(
            tenant_id=request.tenant_id,
            decision=resp.decision.value,
            crag_label=resp.crag_label.value,
            adaptive_strategy=resp.adaptive_action.strategy.value,
            contradiction_count=resp.contradictions.total_contradictions,
            critical_contradictions=resp.contradictions.unresolved_critical_count,
            latency_ms=latency_ms,
        )
        log_evaluation_audit(
            evaluation_id=eval_id,
            request_id=request.request_id,
            tenant_id=request.tenant_id,
            retrieval_round=request.retrieval_round,
            decision=resp.decision.value,
            crag_label=resp.crag_label.value,
            sufficiency_score=resp.sufficiency.overall_score,
            hard_gates=resp.sufficiency.hard_gates_triggered,
            contradiction_count=resp.contradictions.total_contradictions,
            selected_ids=[s.chunk_id for s in selected],
            latency_ms=latency_ms,
            trace_id=trace_id,
        )
        return resp
