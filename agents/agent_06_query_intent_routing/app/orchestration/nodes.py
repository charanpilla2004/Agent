"""LangGraph / Conditional StateGraph Node Implementations for Agent 06."""
import time
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.classifiers.domain_classifier import DomainClassifier
from agents.agent_06_query_intent_routing.app.classifiers.intent_classifier import IntentClassifier
from agents.agent_06_query_intent_routing.app.classifiers.query_type_classifier import QueryTypeClassifier
from agents.agent_06_query_intent_routing.app.complexity.complexity_analyzer import ComplexityAnalyzer
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.decomposition.decomposition_detector import DecompositionDetector
from agents.agent_06_query_intent_routing.app.decomposition.decomposition_validator import DecompositionValidator
from agents.agent_06_query_intent_routing.app.decomposition.subquery_generator import SubQueryGenerator
from agents.agent_06_query_intent_routing.app.detectors.api_requirement_detector import APIRequirementDetector
from agents.agent_06_query_intent_routing.app.detectors.conversation_detector import ConversationDetector
from agents.agent_06_query_intent_routing.app.detectors.database_requirement_detector import DatabaseRequirementDetector
from agents.agent_06_query_intent_routing.app.detectors.document_requirement_detector import DocumentRequirementDetector
from agents.agent_06_query_intent_routing.app.detectors.multi_document_detector import MultiDocumentDetector
from agents.agent_06_query_intent_routing.app.fallback.confidence_evaluator import ConfidenceEvaluator
from agents.agent_06_query_intent_routing.app.fallback.fallback_handler import FallbackHandler
from agents.agent_06_query_intent_routing.app.orchestration.state import Agent6GraphState
from agents.agent_06_query_intent_routing.app.rag_fusion.fusion_eligibility import FusionEligibilityDetector
from agents.agent_06_query_intent_routing.app.rag_fusion.multi_query_generator import MultiQueryGenerator
from agents.agent_06_query_intent_routing.app.rag_fusion.query_generator_validator import QueryGeneratorValidator
from agents.agent_06_query_intent_routing.app.registry.knowledge_base_resolver import KnowledgeBaseResolver
from agents.agent_06_query_intent_routing.app.registry.metadata_registry_client import MetadataRegistryClient
from agents.agent_06_query_intent_routing.app.retrieval_strategy.strategy_selector import StrategySelector
from agents.agent_06_query_intent_routing.app.routing.execution_plan_builder import ExecutionPlanBuilder
from agents.agent_06_query_intent_routing.app.routing.routing_validator import RoutingValidator
from agents.agent_06_query_intent_routing.app.schemas.decomposition import (
    QueryDecompositionResult,
    SubQuery,
    SubQuerySourceType,
)
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import (
    GeneratedSearchQuery,
    RAGFusionPlan,
)
from agents.agent_06_query_intent_routing.app.schemas.response import (
    Agent6Response,
    ClassificationSummary,
    QueryProcessingSummary,
    RequirementsSummary,
)
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    KnowledgeBaseResolution,
    RetrievalStrategy,
    ToolResolution,
)
from agents.agent_06_query_intent_routing.app.security.auth_context import build_authenticated_context
from agents.agent_06_query_intent_routing.app.services.audit_service import AGENT6_LATENCY_SECONDS
from agents.agent_06_query_intent_routing.app.services.context_builder import ContextBuilderService
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient
from agents.agent_06_query_intent_routing.app.tools.tool_matcher import ToolMatcher
from agents.agent_06_query_intent_routing.app.tools.tool_registry import ToolRegistry


class Agent6GraphNodes:
    """Stateless/request-scoped node handlers for the 19-node Agent 06 routing graph."""

    def __init__(
        self,
        *,
        db_session: Optional[Session] = None,
        llm_client: Optional[StructuredLLMClient] = None,
        registry_client: Optional[MetadataRegistryClient] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ):
        self.db_session = db_session
        self.llm = llm_client
        self.context_service = ContextBuilderService(db_session=db_session)
        self.conv_detector = ConversationDetector(llm_client=llm_client)
        self.intent_classifier = IntentClassifier(llm_client=llm_client)
        self.domain_classifier = DomainClassifier(llm_client=llm_client)
        self.doc_req_detector = DocumentRequirementDetector(llm_client=llm_client)
        self.subquery_gen = SubQueryGenerator(llm_client=llm_client)
        self.fusion_gen = MultiQueryGenerator(llm_client=llm_client)
        self.kb_resolver = KnowledgeBaseResolver(db_session=db_session, registry_client=registry_client)
        self.tool_matcher = ToolMatcher(registry=tool_registry)

    @staticmethod
    def _trace(state: Agent6GraphState, node_name: str) -> List[str]:
        return list(state.get("node_trace") or []) + [node_name]

    def input_validation(self, state: Agent6GraphState) -> Dict[str, Any]:
        req = state["request"]
        sec_ctx = build_authenticated_context(req)
        return {
            "security_context": sec_ctx,
            "started_at_perf": state.get("started_at_perf") or time.perf_counter(),
            "node_trace": self._trace(state, "input_validation"),
        }

    def context_builder(self, state: Agent6GraphState) -> Dict[str, Any]:
        req = state["request"]
        sec_ctx = state["security_context"]
        history = self.context_service.build_context(req, sec_ctx)
        conv_sig = self.conv_detector.detect(req.query, history)
        effective_q = conv_sig.reconstructed_query or req.query
        return {
            "history": history,
            "conversation_signal": conv_sig,
            "effective_query": effective_q,
            "node_trace": self._trace(state, "context_builder"),
        }

    def intent_classification(self, state: Agent6GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        intent_res = self.intent_classifier.classify(
            state["request"].query,
            state["conversation_signal"],
            state.get("history", []),
        )
        AGENT6_LATENCY_SECONDS.labels(stage="intent_classification").observe(time.perf_counter() - t0)
        return {
            "intent_details": intent_res,
            "node_trace": self._trace(state, "intent_classification"),
        }

    def domain_classification(self, state: Agent6GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        domain_res = self.domain_classifier.classify(
            state["request"].query,
            state["conversation_signal"],
            state.get("history", []),
        )
        AGENT6_LATENCY_SECONDS.labels(stage="domain_classification").observe(time.perf_counter() - t0)
        return {
            "domain_details": domain_res,
            "node_trace": self._trace(state, "domain_classification"),
        }

    def resource_requirement_detection(self, state: Agent6GraphState) -> Dict[str, Any]:
        effective_q = state["effective_query"]
        intent_res = state["intent_details"]
        domain_res = state["domain_details"]
        conv_sig = state["conversation_signal"]

        db_req = DatabaseRequirementDetector.detect(query=effective_q, intent=intent_res.intent)
        api_req = APIRequirementDetector.detect(query=effective_q, intent=intent_res.intent)
        retrieval_req = self.doc_req_detector.detect(
            query=effective_q,
            intent_res=intent_res,
            domain_res=domain_res,
            conv_signal=conv_sig,
            has_sql_only=db_req.requires_database_query and not api_req.requires_api_call,
            has_api_only=api_req.requires_api_call and not db_req.requires_database_query,
        )
        multi_doc_req = MultiDocumentDetector.detect(
            query=effective_q,
            intent_res=intent_res,
            domain_res=domain_res,
            retrieval_req=retrieval_req,
        )
        return {
            "database_requirement_details": db_req,
            "api_requirement_details": api_req,
            "retrieval_requirement_details": retrieval_req,
            "multi_document_details": multi_doc_req,
            "node_trace": self._trace(state, "resource_requirement_detection"),
        }

    def query_type_classification(self, state: Agent6GraphState) -> Dict[str, Any]:
        qtype = QueryTypeClassifier.classify(
            intent_res=state["intent_details"],
            retrieval_req=state["retrieval_requirement_details"],
            db_req=state["database_requirement_details"],
            api_req=state["api_requirement_details"],
            multi_doc_req=state["multi_document_details"],
        )
        return {
            "query_type_details": qtype,
            "node_trace": self._trace(state, "query_type_classification"),
        }

    def complexity_analysis(self, state: Agent6GraphState) -> Dict[str, Any]:
        complexity = ComplexityAnalyzer.analyze(
            query=state["effective_query"],
            intent_res=state["intent_details"],
            domain_res=state["domain_details"],
            retrieval_req=state["retrieval_requirement_details"],
            db_req=state["database_requirement_details"],
            api_req=state["api_requirement_details"],
            multi_doc_req=state["multi_document_details"],
        )
        return {
            "complexity": complexity,
            "node_trace": self._trace(state, "complexity_analysis"),
        }

    def decomposition_detector(self, state: Agent6GraphState) -> Dict[str, Any]:
        should_decomp, reason = DecompositionDetector.should_decompose(
            query=state["effective_query"],
            intent_res=state["intent_details"],
            domain_res=state["domain_details"],
            db_req=state["database_requirement_details"],
            api_req=state["api_requirement_details"],
            multi_doc_req=state["multi_document_details"],
        )
        default_res = QueryDecompositionResult(
            decomposition_required=False,
            method="NONE",
            reason=reason,
            sub_queries=[],
            execution_waves=[],
            validation_passed=True,
            confidence=0.95,
        )
        return {
            "should_decompose": should_decomp,
            "decomposition_reason": reason,
            "decomposition_result": default_res,
            "node_trace": self._trace(state, "decomposition_detector"),
        }

    def query_decomposition(self, state: Agent6GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        raw_subs, method = self.subquery_gen.generate(
            request_id=state["request"].request_id,
            query=state["request"].query,
            security_context=state["security_context"],
            intent_res=state["intent_details"],
            domain_res=state["domain_details"],
            db_req=state["database_requirement_details"],
            api_req=state["api_requirement_details"],
            conv_signal=state["conversation_signal"],
            depth=1,
        )
        AGENT6_LATENCY_SECONDS.labels(stage="decomposition").observe(time.perf_counter() - t0)
        return {
            "decomposition_result": QueryDecompositionResult(
                decomposition_required=len(raw_subs) > 1,
                method=method,
                reason=state.get("decomposition_reason", ""),
                sub_queries=raw_subs,
            ),
            "node_trace": self._trace(state, "query_decomposition"),
        }

    def decomposition_validation(self, state: Agent6GraphState) -> Dict[str, Any]:
        req = state["request"]
        sec_ctx = state["security_context"]
        raw = state["decomposition_result"]
        validated_subs, waves, val_errors = DecompositionValidator.validate(
            original_query=req.query,
            sub_queries=raw.sub_queries,
            security_context=sec_ctx,
        )
        if val_errors or not validated_subs:
            fb_sq = SubQuery(
                sub_query_id="SQ-001",
                original_query_id=req.request_id,
                sub_query=state["effective_query"],
                intent=state["intent_details"].intent.value,
                domain=state["domain_details"].domain.value,
                subdomain=state["domain_details"].subdomain,
                expected_information="Fallback atomic query",
                required_source_type=SubQuerySourceType.DOCUMENT,
                dependencies=[],
                execution_priority=1,
                depth=1,
                tenant_id=sec_ctx.tenant_id,
                user_id=sec_ctx.user_id,
            )
            res = QueryDecompositionResult(
                decomposition_required=False,
                method="FALLBACK",
                reason=f"Decomposition validation failed ({'; '.join(val_errors)}); fell back to original query.",
                sub_queries=[fb_sq],
                execution_waves=[["SQ-001"]],
                validation_passed=False,
                validation_errors=val_errors,
                confidence=0.60,
                fallback_applied=True,
            )
        else:
            res = QueryDecompositionResult(
                decomposition_required=len(validated_subs) > 1,
                method=raw.method,
                reason=raw.reason,
                sub_queries=validated_subs,
                execution_waves=waves,
                validation_passed=True,
                validation_errors=[],
                confidence=0.92 if raw.method in {"HYBRID", "RULE_BASED"} else 0.85,
            )
        return {
            "decomposition_result": res,
            "node_trace": self._trace(state, "decomposition_validation"),
        }

    def rag_fusion_eligibility(self, state: Agent6GraphState) -> Dict[str, Any]:
        eligible, reason = FusionEligibilityDetector.is_eligible(
            query=state["effective_query"],
            intent_res=state["intent_details"],
            query_type_res=state["query_type_details"],
            retrieval_req=state["retrieval_requirement_details"],
            decomp_res=state["decomposition_result"],
        )
        default_plan = RAGFusionPlan(
            rag_fusion_required=False,
            eligibility_reason=reason,
            original_query_included=bool(state["retrieval_requirement_details"].requires_document_retrieval),
            generated_search_queries=[],
            rrf_enabled=False,
            rrf_k=settings.RAG_FUSION_RRF_K,
            per_query_top_k=settings.RAG_FUSION_TOP_K,
            final_top_k=settings.RAG_FUSION_TOP_K,
            confidence=0.95,
        )
        return {
            "should_rag_fusion": eligible,
            "fusion_reason": reason,
            "rag_fusion_plan": default_plan,
            "node_trace": self._trace(state, "rag_fusion_eligibility"),
        }

    def multi_query_generation(self, state: Agent6GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        sec_ctx = state["security_context"]
        eff_q = state["effective_query"]
        try:
            raw_queries, fallback = self.fusion_gen.generate(
                query=eff_q,
                security_context=sec_ctx,
                domain_res=state["domain_details"],
                decomp_res=state["decomposition_result"],
            )
        except Exception as exc:
            fallback = True
            raw_queries = [
                GeneratedSearchQuery(
                    query_id="RF-001",
                    query_text=eff_q,
                    is_original=True,
                    generation_method="ORIGINAL",
                    domain=state["domain_details"].domain.value,
                    tenant_id=sec_ctx.tenant_id,
                )
            ]
        AGENT6_LATENCY_SECONDS.labels(stage="rag_fusion_generation").observe(time.perf_counter() - t0)
        plan = RAGFusionPlan(
            rag_fusion_required=len(raw_queries) > 1,
            eligibility_reason=state.get("fusion_reason", ""),
            original_query_included=True,
            generated_search_queries=raw_queries,
            rrf_enabled=len(raw_queries) > 1,
            rrf_k=settings.RAG_FUSION_RRF_K,
            per_query_top_k=settings.RAG_FUSION_TOP_K,
            final_top_k=settings.RAG_FUSION_TOP_K,
            fallback_applied=fallback,
        )
        return {
            "rag_fusion_plan": plan,
            "node_trace": self._trace(state, "multi_query_generation"),
        }

    def query_generation_validation(self, state: Agent6GraphState) -> Dict[str, Any]:
        plan = state["rag_fusion_plan"]
        validated, warnings = QueryGeneratorValidator.validate(
            original_query=state["effective_query"],
            generated_queries=plan.generated_search_queries,
            security_context=state["security_context"],
        )
        updated_plan = plan.model_copy(
            update={
                "rag_fusion_required": len(validated) > 1,
                "original_query_included": any(q.is_original for q in validated),
                "generated_search_queries": validated,
                "rrf_enabled": len(validated) > 1,
                "confidence": 0.88 if not warnings else 0.78,
            }
        )
        return {
            "rag_fusion_plan": updated_plan,
            "node_trace": self._trace(state, "query_generation_validation"),
        }

    def metadata_registry_resolution(self, state: Agent6GraphState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not state["retrieval_requirement_details"].requires_document_retrieval:
            kb_res = KnowledgeBaseResolution(
                tenant_id=state["security_context"].tenant_id,
                has_indexed_documents=False,
                confidence=1.0,
            )
        else:
            kb_res = self.kb_resolver.resolve(
                security_context=state["security_context"],
                domain_res=state["domain_details"],
                multi_doc_req=state["multi_document_details"],
                requested_document_id=state["request"].document_id,
            )
        AGENT6_LATENCY_SECONDS.labels(stage="metadata_registry").observe(time.perf_counter() - t0)

        # Attach authorized KB candidates to document sub-queries & update complexity with full KB/fusion facts
        decomp = state["decomposition_result"]
        if decomp.sub_queries and kb_res.knowledge_base_ids:
            updated_sqs = []
            for sq in decomp.sub_queries:
                if sq.required_source_type in {SubQuerySourceType.DOCUMENT, SubQuerySourceType.MULTI_DOCUMENT, SubQuerySourceType.HYBRID}:
                    sq = sq.model_copy(update={"knowledge_base_candidates": list(kb_res.knowledge_base_ids)})
                updated_sqs.append(sq)
            decomp = decomp.model_copy(update={"sub_queries": updated_sqs})

        # Update domain registry_verified flag if matching KB exists
        domain_res = state["domain_details"].model_copy(
            update={
                "registry_verified": any(
                    c.domain == state["domain_details"].domain.value for c in kb_res.candidates
                )
            }
        )
        return {
            "knowledge_base_resolution": kb_res,
            "decomposition_result": decomp,
            "domain_details": domain_res,
            "node_trace": self._trace(state, "metadata_registry_resolution"),
        }

    def tool_registry_resolution(self, state: Agent6GraphState) -> Dict[str, Any]:
        tool_res = self.tool_matcher.match(
            security_context=state["security_context"],
            domain_res=state["domain_details"],
            db_req=state["database_requirement_details"],
            api_req=state["api_requirement_details"],
        )
        # Recompute final deterministic complexity using actual decomposition, RAG-Fusion & KB counts
        complexity = ComplexityAnalyzer.analyze(
            query=state["effective_query"],
            intent_res=state["intent_details"],
            domain_res=state["domain_details"],
            retrieval_req=state["retrieval_requirement_details"],
            db_req=state["database_requirement_details"],
            api_req=state["api_requirement_details"],
            multi_doc_req=state["multi_document_details"],
            decomp_res=state["decomposition_result"],
            fusion_plan=state["rag_fusion_plan"],
            kb_res=state["knowledge_base_resolution"],
        )
        return {
            "tool_resolution": tool_res,
            "complexity": complexity,
            "node_trace": self._trace(state, "tool_registry_resolution"),
        }

    def retrieval_strategy_selection(self, state: Agent6GraphState) -> Dict[str, Any]:
        strategy = StrategySelector.select(
            intent_res=state["intent_details"],
            query_type_res=state["query_type_details"],
            domain_res=state["domain_details"],
            retrieval_req=state["retrieval_requirement_details"],
            multi_doc_req=state["multi_document_details"],
            complexity=state["complexity"],
            decomp_res=state["decomposition_result"],
            fusion_plan=state["rag_fusion_plan"],
        )
        return {
            "retrieval_strategy": strategy,
            "node_trace": self._trace(state, "retrieval_strategy_selection"),
        }

    def confidence_evaluation(self, state: Agent6GraphState) -> Dict[str, Any]:
        conf = ConfidenceEvaluator.evaluate(
            intent_res=state["intent_details"],
            query_type_res=state["query_type_details"],
            domain_res=state["domain_details"],
            retrieval_req=state["retrieval_requirement_details"],
            decomp_res=state["decomposition_result"],
            fusion_plan=state["rag_fusion_plan"],
            kb_res=state["knowledge_base_resolution"],
        )
        return {
            "confidence": conf,
            "node_trace": self._trace(state, "confidence_evaluation"),
        }

    def fallback_handler(self, state: Agent6GraphState) -> Dict[str, Any]:
        route, dec_status, final_strategy, fallback_reason, clar_prompt, fallback_resp = FallbackHandler.resolve(
            intent_res=state["intent_details"],
            query_type_res=state["query_type_details"],
            retrieval_req=state["retrieval_requirement_details"],
            db_req=state["database_requirement_details"],
            api_req=state["api_requirement_details"],
            kb_res=state["knowledge_base_resolution"],
            tool_res=state["tool_resolution"],
            confidence=state["confidence"],
            strategy=state["retrieval_strategy"],
        )
        decision = ExecutionPlanBuilder.build(
            route=route,
            decision_status=dec_status,
            strategy=final_strategy,
            security_context=state["security_context"],
            kb_res=state["knowledge_base_resolution"],
            tool_res=state["tool_resolution"],
            fusion_plan=state["rag_fusion_plan"],
            fallback_reason=fallback_reason,
            clarification_prompt=clar_prompt,
            fallback_response=fallback_resp,
        )
        validated = RoutingValidator.validate(
            decision=decision,
            security_context=state["security_context"],
            decomp_res=state["decomposition_result"],
            fusion_plan=state["rag_fusion_plan"],
        )
        return {
            "retrieval_strategy": final_strategy,
            "routing_decision": validated,
            "node_trace": self._trace(state, "fallback_handler"),
        }

    def routing_decision(self, state: Agent6GraphState) -> Dict[str, Any]:
        req = state["request"]
        sec_ctx = state["security_context"]
        decision = state["routing_decision"]
        decomp = state["decomposition_result"]
        fusion = state["rag_fusion_plan"]
        traces = self._trace(state, "routing_decision")
        duration_ms = round((time.perf_counter() - state["started_at_perf"]) * 1000.0, 3)

        response = Agent6Response(
            request_id=req.request_id,
            trace_id=req.trace_id,
            tenant_id=sec_ctx.tenant_id,
            user_id=sec_ctx.user_id,
            conversation_id=req.conversation_id,
            session_id=req.session_id,
            security_context=sec_ctx,
            classification=ClassificationSummary(
                intent=state["intent_details"].intent.value,
                query_type=state["query_type_details"].query_type.value,
                domain=state["domain_details"].domain.value,
                subdomain=state["domain_details"].subdomain,
            ),
            requirements=RequirementsSummary(
                document_retrieval=state["retrieval_requirement_details"].requires_document_retrieval,
                database_query=state["database_requirement_details"].requires_database_query,
                api_call=state["api_requirement_details"].requires_api_call,
                multiple_documents=state["multi_document_details"].requires_multiple_documents,
            ),
            query_processing=QueryProcessingSummary(
                decomposition_required=decomp.decomposition_required,
                rag_fusion_required=fusion.rag_fusion_required,
                retrieval_strategy=decision.retrieval_strategy,
                sub_queries=[sq.model_dump(mode="json") for sq in decomp.sub_queries],
                generated_search_queries=[gq.model_dump(mode="json") for gq in fusion.generated_search_queries],
            ),
            execution_plan=decision.execution_plan,
            complexity=state["complexity"],
            confidence=state["confidence"],
            decision_status=decision.decision_status,
            fallback_reason=decision.fallback_reason,
            intent_details=state["intent_details"],
            query_type_details=state["query_type_details"],
            domain_details=state["domain_details"],
            retrieval_requirement_details=state["retrieval_requirement_details"],
            database_requirement_details=state["database_requirement_details"],
            api_requirement_details=state["api_requirement_details"],
            multi_document_details=state["multi_document_details"],
            conversation_signal=state["conversation_signal"],
            decomposition_result=decomp,
            rag_fusion_plan=fusion,
            knowledge_base_resolution=state["knowledge_base_resolution"],
            tool_resolution=state["tool_resolution"],
            node_trace=traces,
            processing_duration_ms=duration_ms,
        )
        return {
            "node_trace": traces,
            "response": response,
        }
