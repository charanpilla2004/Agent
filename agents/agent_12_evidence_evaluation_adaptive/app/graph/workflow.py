"""LangGraph Conditional StateGraph Workflow for Agent 12 Evidence Evaluation & Adaptive Retrieval."""
import time
from typing import Any, Callable, Dict, Optional

from agents.agent_12_evidence_evaluation_adaptive.app.config.policies import policy_registry
from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.exceptions import Agent12SecurityViolationError
from agents.agent_12_evidence_evaluation_adaptive.app.graph.state import Agent12GraphState
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import (
    AuthorityEvaluationSummary,
    ContradictionSummary,
    CoverageEvaluationSummary,
    FreshnessEvaluationSummary,
    RedundancySummary,
    RelevanceEvaluationSummary,
)
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.output_schema import AgentStatus, EvaluationDecision
from agents.agent_12_evidence_evaluation_adaptive.app.services.abstention_manager import AbstentionManager
from agents.agent_12_evidence_evaluation_adaptive.app.services.adaptive_retrieval import AdaptiveRetrievalController
from agents.agent_12_evidence_evaluation_adaptive.app.services.authority_evaluator import AuthorityEvaluator
from agents.agent_12_evidence_evaluation_adaptive.app.services.contradiction_detector import ContradictionDetector
from agents.agent_12_evidence_evaluation_adaptive.app.services.coverage_evaluator import CoverageEvaluator
from agents.agent_12_evidence_evaluation_adaptive.app.services.evidence_preprocessor import EvidencePreprocessor
from agents.agent_12_evidence_evaluation_adaptive.app.services.freshness_evaluator import FreshnessEvaluator
from agents.agent_12_evidence_evaluation_adaptive.app.services.llm_judge_client import Agent12LLMJudge
from agents.agent_12_evidence_evaluation_adaptive.app.services.query_reformulation import QueryReformulationService
from agents.agent_12_evidence_evaluation_adaptive.app.services.redundancy_detector import RedundancyDetector
from agents.agent_12_evidence_evaluation_adaptive.app.services.relevance_evaluator import RelevanceEvaluator
from agents.agent_12_evidence_evaluation_adaptive.app.services.retrieval_retry_manager import RetrievalRetryManager
from agents.agent_12_evidence_evaluation_adaptive.app.services.sufficiency_evaluator import SufficiencyEvaluator

try:
    from langgraph.graph import END as _LG_END, StateGraph as _LGStateGraph
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    _LG_END = "__end__"
    _LGStateGraph = None


class ConditionalStateGraph:
    """API-compatible LangGraph StateGraph runner with bounded execution steps."""

    END = "__end__"

    def __init__(self, _state_schema: Any = None) -> None:
        self._nodes: Dict[str, Callable[[Agent12GraphState], Dict[str, Any]]] = {}
        self._edges: Dict[str, str] = {}
        self._cond_edges: Dict[str, tuple[Callable[[Agent12GraphState], str], Dict[str, str]]] = {}
        self._entry_point: Optional[str] = None

    def add_node(self, name: str, fn: Callable[[Agent12GraphState], Dict[str, Any]]) -> None:
        self._nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self._entry_point = name

    def add_edge(self, src: str, dst: str) -> None:
        self._edges[src] = dst

    def add_conditional_edges(
        self,
        src: str,
        router_fn: Callable[[Agent12GraphState], str],
        mapping: Dict[str, str],
    ) -> None:
        self._cond_edges[src] = (router_fn, mapping)

    def compile(self) -> "_CompiledAgent12Graph":
        return _CompiledAgent12Graph(self)


class _CompiledAgent12Graph:
    def __init__(self, builder: ConditionalStateGraph) -> None:
        self.builder = builder

    def invoke(self, initial_state: Dict[str, Any]) -> Agent12GraphState:
        state: Dict[str, Any] = dict(initial_state)
        current = self.builder._entry_point
        steps = 0
        max_steps = 32
        while current and current != ConditionalStateGraph.END:
            steps += 1
            if steps > max_steps:
                raise RuntimeError("Agent 12 workflow exceeded safety step ceiling.")
            fn = self.builder._nodes[current]
            updates = fn(state)  # type: ignore[arg-type]
            if isinstance(updates, dict):
                state.update(updates)
            if current in self.builder._cond_edges:
                router_fn, mapping = self.builder._cond_edges[current]
                branch = router_fn(state)  # type: ignore[arg-type]
                current = mapping.get(branch, ConditionalStateGraph.END)
            elif current in self.builder._edges:
                current = self.builder._edges[current]
            else:
                current = ConditionalStateGraph.END
        return state  # type: ignore[return-value]


class Agent12GraphNodes:
    """Nine-stage modular LangGraph node implementations for Agent 12."""

    def __init__(
        self,
        *,
        preprocessor: Optional[EvidencePreprocessor] = None,
        relevance_evaluator: Optional[RelevanceEvaluator] = None,
        redundancy_detector: Optional[RedundancyDetector] = None,
        contradiction_detector: Optional[ContradictionDetector] = None,
    ) -> None:
        self.preprocessor = preprocessor or EvidencePreprocessor()
        self.relevance_evaluator = relevance_evaluator or RelevanceEvaluator(llm_judge=Agent12LLMJudge())
        self.redundancy_detector = redundancy_detector or RedundancyDetector()
        self.contradiction_detector = contradiction_detector or ContradictionDetector()

    def _record_step(self, state: Agent12GraphState, node: str, t0: float, note: str) -> tuple[list, dict]:
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        trail = list(state.get("audit_trail") or [])
        timings = dict(state.get("node_timings_ms") or {})
        timings[node] = ms
        trail.append({"node": node, "duration_ms": ms, "note": note})
        return trail, timings

    def preprocess_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        verified_tenant = state.get("verified_tenant_id")
        policy = policy_registry.get_policy(req.tenant_id, req.policy_override)
        retry_guard = RetrievalRetryManager.evaluate_guards(req)

        if verified_tenant and verified_tenant.strip() != req.tenant_id.strip():
            trail, timings = self._record_step(state, "preprocess", t0, "Security tenant mismatch at request level")
            return {
                "policy": policy,
                "retry_guard": retry_guard,
                "security_blocked": True,
                "security_error_message": (
                    f"Authenticated tenant '{verified_tenant}' mismatch with request tenant '{req.tenant_id}'."
                ),
                "usable_chunks": [],
                "invalid_chunks": [],
                "security_blocked_ids": [e.chunk_id for e in req.retrieved_evidence],
                "exact_duplicate_count": 0,
                "audit_trail": trail,
                "node_timings_ms": timings,
            }

        try:
            batch = self.preprocessor.preprocess(
                expected_tenant_id=req.tenant_id,
                evidence_items=req.retrieved_evidence,
                document_metadata_map=req.document_metadata,
                fail_fast_on_security=True,
            )
        except Agent12SecurityViolationError as exc:
            trail, timings = self._record_step(state, "preprocess", t0, f"Cross-tenant block: {exc.message}")
            return {
                "policy": policy,
                "retry_guard": retry_guard,
                "security_blocked": True,
                "security_error_message": exc.message,
                "usable_chunks": [],
                "invalid_chunks": [],
                "security_blocked_ids": [exc.details.get("chunk_id", "unknown")],
                "exact_duplicate_count": 0,
                "audit_trail": trail,
                "node_timings_ms": timings,
            }

        trail, timings = self._record_step(
            state,
            "preprocess",
            t0,
            f"usable={len(batch.usable)}, invalid={len(batch.invalid)}, exact_dups={batch.exact_duplicate_count}",
        )
        return {
            "policy": policy,
            "retry_guard": retry_guard,
            "security_blocked": False,
            "security_error_message": None,
            "usable_chunks": batch.usable,
            "invalid_chunks": batch.invalid,
            "security_blocked_ids": batch.security_blocked_ids,
            "exact_duplicate_count": batch.exact_duplicate_count,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def relevance_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        usable = list(state.get("usable_chunks") or [])
        resolved_comps = CoverageEvaluator.resolve_components(req.original_query, req.query_decomposition)
        summary = self.relevance_evaluator.evaluate(
            original_query=req.original_query,
            chunks=usable,
            components=resolved_comps,
            user_jurisdiction=req.user_jurisdiction,
            user_department=req.user_department,
            use_llm_judge=req.execution_constraints.use_llm_judge,
        )
        trail, timings = self._record_step(
            state,
            "relevance",
            t0,
            f"agg={summary.aggregate_relevance_score:.3f}, high={summary.high_count}, irr={summary.irrelevant_count}",
        )
        return {
            "relevance_summary": summary,
            "resolved_components": resolved_comps,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def coverage_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        rel_sum = state.get("relevance_summary") or RelevanceEvaluationSummary()
        comps_in = state.get("resolved_components") or req.query_decomposition
        cov_sum, resolved_comps = CoverageEvaluator.evaluate(
            original_query=req.original_query,
            components=comps_in,
            chunks=list(state.get("usable_chunks") or []),
            relevance_results=rel_sum.chunk_results,
        )
        trail, timings = self._record_step(
            state,
            "coverage",
            t0,
            f"supported={cov_sum.supported_required_components}/{cov_sum.total_required_components}, weighted={cov_sum.weighted_coverage:.3f}",
        )
        return {
            "coverage_summary": cov_sum,
            "resolved_components": resolved_comps,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def redundancy_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        rel_sum = state.get("relevance_summary") or RelevanceEvaluationSummary()
        red_sum, retained = self.redundancy_detector.analyze(
            chunks=list(state.get("usable_chunks") or []),
            relevance_results=rel_sum.chunk_results,
            max_selected=req.execution_constraints.max_selected_chunks,
        )
        trail, timings = self._record_step(
            state,
            "redundancy",
            t0,
            f"retained={len(retained)}, dup_ratio={red_sum.duplicate_ratio:.2f}, div={red_sum.diversity_score:.3f}",
        )
        return {
            "redundancy_summary": red_sum,
            "retained_chunks": retained,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def contradiction_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        policy = state["policy"]
        retained = list(state.get("retained_chunks") or state.get("usable_chunks") or [])
        con_sum = self.contradiction_detector.analyze(chunks=retained, policy=policy)
        trail, timings = self._record_step(
            state,
            "contradiction",
            t0,
            f"total={con_sum.total_contradictions}, unresolved_critical={con_sum.unresolved_critical_count}",
        )
        return {"contradiction_summary": con_sum, "audit_trail": trail, "node_timings_ms": timings}

    def authority_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        policy = state["policy"]
        retained = list(state.get("retained_chunks") or state.get("usable_chunks") or [])
        auth_sum = AuthorityEvaluator.evaluate(chunks=retained, policy=policy)
        trail, timings = self._record_step(
            state,
            "authority",
            t0,
            f"agg={auth_sum.aggregate_authority_score:.3f}, highest={auth_sum.highest_authority_label.value}",
        )
        return {"authority_summary": auth_sum, "audit_trail": trail, "node_timings_ms": timings}

    def freshness_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        policy = state["policy"]
        retained = list(state.get("retained_chunks") or state.get("usable_chunks") or [])
        fresh_sum = FreshnessEvaluator.evaluate(
            original_query=req.original_query,
            chunks=retained,
            policy=policy,
            reference_date=req.reference_date,
            document_metadata_map=req.document_metadata,
        )
        trail, timings = self._record_step(
            state,
            "freshness",
            t0,
            f"agg={fresh_sum.aggregate_freshness_score:.3f}, historical={fresh_sum.historical_query_detected}",
        )
        return {"freshness_summary": fresh_sum, "audit_trail": trail, "node_timings_ms": timings}

    def sufficiency_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        policy = state["policy"]
        guard = state["retry_guard"]
        sec_block = bool(state.get("security_blocked", False))

        rel_sum = state.get("relevance_summary") or RelevanceEvaluationSummary()
        cov_sum = state.get("coverage_summary") or CoverageEvaluationSummary()
        con_sum = state.get("contradiction_summary") or ContradictionSummary()
        auth_sum = state.get("authority_summary") or AuthorityEvaluationSummary()
        fresh_sum = state.get("freshness_summary") or FreshnessEvaluationSummary()
        red_sum = state.get("redundancy_summary") or RedundancySummary()

        usable_count = len(state.get("usable_chunks") or [])
        breakdown, decision = SufficiencyEvaluator.evaluate(
            policy=policy,
            security_blocked=sec_block,
            relevance=rel_sum,
            coverage=cov_sum,
            contradictions=con_sum,
            authority=auth_sum,
            freshness=fresh_sum,
            redundancy=red_sum,
            valid_evidence_count=usable_count,
            retries_exhausted=guard.retries_exhausted,
            allow_partial_answer=req.execution_constraints.allow_partial_answer,
            domain=req.domain,
        )

        trail, timings = self._record_step(
            state,
            "sufficiency",
            t0,
            f"score={breakdown.overall_score:.3f}, crag={breakdown.crag_label.value}, decision={decision.value}",
        )
        return {
            "relevance_summary": rel_sum,
            "coverage_summary": cov_sum,
            "contradiction_summary": con_sum,
            "authority_summary": auth_sum,
            "freshness_summary": fresh_sum,
            "redundancy_summary": red_sum,
            "sufficiency_breakdown": breakdown,
            "decision": decision,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }

    def decision_and_adaptive_node(self, state: Agent12GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        req = state["request"]
        policy = state["policy"]
        guard = state["retry_guard"]
        sec_block = bool(state.get("security_blocked", False))
        decision = state["decision"]
        breakdown = state["sufficiency_breakdown"]

        rel_sum = state["relevance_summary"]
        cov_sum = state["coverage_summary"]
        con_sum = state["contradiction_summary"]
        auth_sum = state["authority_summary"]
        fresh_sum = state["freshness_summary"]
        red_sum = state["redundancy_summary"]
        retained = list(state.get("retained_chunks") or [])

        reflection = AdaptiveRetrievalController.compute_self_rag_signals(
            valid_evidence_count=len(state.get("usable_chunks") or []),
            relevance=rel_sum,
            coverage=cov_sum,
            contradictions=con_sum,
            decision=decision,
        )

        action_plan = AdaptiveRetrievalController.build_action_plan(
            original_query=req.original_query,
            decision=decision,
            crag_label=breakdown.crag_label,
            relevance=rel_sum,
            coverage=cov_sum,
            redundancy=red_sum,
            authority=auth_sum,
            freshness=fresh_sum,
            contradictions=con_sum,
            allow_external_fallback=req.execution_constraints.allow_external_fallback,
            retries_exhausted=guard.retries_exhausted,
            stop_reason=guard.stop_reason,
        )

        if action_plan.should_retry and req.execution_constraints.max_reformulations > 0:
            reformulated = QueryReformulationService.generate_reformulated_queries(
                request=req,
                missing_components=action_plan.target_missing_components,
                failure_reason=action_plan.reason,
                previous_query_hashes=guard.previous_query_hashes,
                validated_query=state.get("validated_query_obj"),
                routing_plan=state.get("routing_plan_obj"),
                max_queries=min(req.execution_constraints.max_queries_per_round, 3),
            )
            action_plan.reformulated_queries = reformulated

        selected, rejected_ids = AdaptiveRetrievalController.select_evidence_for_generation(
            retained_chunks=retained,
            relevance=rel_sum,
            authority=auth_sum,
            freshness=fresh_sum,
            contradictions=con_sum,
            policy=policy,
            decision=decision,
            max_selected=req.execution_constraints.max_selected_chunks,
        )
        # Ensure all invalid & duplicate-dropped IDs are tracked cleanly in rejected list
        rejected_all = list(dict.fromkeys(
            list(state.get("security_blocked_ids") or [])
            + [c.chunk_id for c in (state.get("invalid_chunks") or [])]
            + list(red_sum.dropped_duplicate_ids)
            + rejected_ids
        ))

        abstention = AbstentionManager.build_guidance(
            decision=decision,
            sufficiency=breakdown,
            coverage=cov_sum,
            contradictions=con_sum,
            freshness=fresh_sum,
            security_blocked=sec_block,
        )

        status_map = {
            EvaluationDecision.PASS_TO_GENERATION: AgentStatus.SUCCESS,
            EvaluationDecision.ADAPTIVE_RETRIEVE_MORE: AgentStatus.ADAPTIVE_RETRY_REQUIRED,
            EvaluationDecision.REFORMULATE_AND_RETRY: AgentStatus.ADAPTIVE_RETRY_REQUIRED,
            EvaluationDecision.PARTIAL_GENERATION: AgentStatus.PARTIAL_EVIDENCE,
            EvaluationDecision.ABSTAIN: AgentStatus.INSUFFICIENT_ABSTAIN,
            EvaluationDecision.ESCALATE: AgentStatus.ESCALATION_REQUIRED,
            EvaluationDecision.REJECT_UNAUTHORIZED: AgentStatus.SECURITY_BLOCKED,
        }
        status = status_map.get(decision, AgentStatus.SUCCESS)

        trail, timings = self._record_step(
            state,
            "decision_and_adaptive",
            t0,
            f"status={status.value}, selected={len(selected)}, retry={action_plan.should_retry}",
        )
        return {
            "reflection_signals": reflection,
            "adaptive_action": action_plan,
            "selected_evidence": selected,
            "rejected_evidence_ids": rejected_all,
            "abstention_guidance": abstention,
            "status": status,
            "audit_trail": trail,
            "node_timings_ms": timings,
        }


def _route_after_preprocess(state: Agent12GraphState) -> str:
    if state.get("security_blocked"):
        return "security_blocked"
    if not state.get("usable_chunks"):
        return "no_usable_evidence"
    return "evaluate_evidence"


def build_agent12_workflow(nodes: Optional[Agent12GraphNodes] = None) -> Any:
    """Builds & compiles the conditional LangGraph StateGraph workflow for Agent 12."""
    n = nodes or Agent12GraphNodes()
    end_node = _LG_END if HAS_LANGGRAPH else ConditionalStateGraph.END
    graph = _LGStateGraph(Agent12GraphState) if HAS_LANGGRAPH else ConditionalStateGraph(Agent12GraphState)

    graph.add_node("preprocess", n.preprocess_node)
    graph.add_node("relevance", n.relevance_node)
    graph.add_node("coverage", n.coverage_node)
    graph.add_node("redundancy", n.redundancy_node)
    graph.add_node("contradiction", n.contradiction_node)
    graph.add_node("authority", n.authority_node)
    graph.add_node("freshness", n.freshness_node)
    graph.add_node("sufficiency", n.sufficiency_node)
    graph.add_node("decision_and_adaptive", n.decision_and_adaptive_node)

    graph.set_entry_point("preprocess")
    graph.add_conditional_edges(
        "preprocess",
        _route_after_preprocess,
        {
            "security_blocked": "sufficiency",
            "no_usable_evidence": "sufficiency",
            "evaluate_evidence": "relevance",
        },
    )
    graph.add_edge("relevance", "coverage")
    graph.add_edge("coverage", "redundancy")
    graph.add_edge("redundancy", "contradiction")
    graph.add_edge("contradiction", "authority")
    graph.add_edge("authority", "freshness")
    graph.add_edge("freshness", "sufficiency")
    graph.add_edge("sufficiency", "decision_and_adaptive")
    graph.add_edge("decision_and_adaptive", end_node)

    return graph.compile()
