"""Module 11 Facade coordinating decomposition detection, generation, validation & safe fallback."""
from typing import List, Optional

from agents.agent_06_query_intent_routing.app.decomposition.decomposition_detector import DecompositionDetector
from agents.agent_06_query_intent_routing.app.decomposition.decomposition_validator import DecompositionValidator
from agents.agent_06_query_intent_routing.app.decomposition.subquery_generator import SubQueryGenerator
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    ConversationSignal,
    DatabaseRequirement,
    DomainClassification,
    IntentClassification,
    MultiDocumentRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import (
    QueryDecompositionResult,
    SubQuery,
    SubQuerySourceType,
)
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


class QueryDecomposer:
    """Orchestrates Modules 11.1-11.5 with fail-safe single-query fallback."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.generator = SubQueryGenerator(llm_client=llm_client)

    def decompose(
        self,
        *,
        request_id: str,
        query: str,
        security_context: AuthenticatedContext,
        intent_res: IntentClassification,
        domain_res: DomainClassification,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        multi_doc_req: MultiDocumentRequirement,
        conv_signal: ConversationSignal,
        kb_candidates: Optional[List[str]] = None,
    ) -> QueryDecompositionResult:
        should_decomp, reason = DecompositionDetector.should_decompose(
            query=conv_signal.reconstructed_query or query,
            intent_res=intent_res,
            domain_res=domain_res,
            db_req=db_req,
            api_req=api_req,
            multi_doc_req=multi_doc_req,
        )
        if not should_decomp:
            return QueryDecompositionResult(
                decomposition_required=False,
                method="NONE",
                reason=reason,
                sub_queries=[],
                execution_waves=[],
                validation_passed=True,
                confidence=0.95,
            )

        raw_subs, method = self.generator.generate(
            request_id=request_id,
            query=query,
            security_context=security_context,
            intent_res=intent_res,
            domain_res=domain_res,
            db_req=db_req,
            api_req=api_req,
            conv_signal=conv_signal,
            kb_candidates=kb_candidates,
            depth=1,
        )

        validated_subs, waves, val_errors = DecompositionValidator.validate(
            original_query=query,
            sub_queries=raw_subs,
            security_context=security_context,
        )

        if val_errors or len(validated_subs) == 0:
            # Safe fallback to atomic original query (never leaks or breaks pipeline)
            fallback_sq = SubQuery(
                sub_query_id="SQ-001",
                original_query_id=request_id,
                sub_query=conv_signal.reconstructed_query or query,
                intent=intent_res.intent.value,
                domain=domain_res.domain.value,
                subdomain=domain_res.subdomain,
                expected_information="Fallback atomic query",
                required_source_type=SubQuerySourceType.DOCUMENT,
                knowledge_base_candidates=list(kb_candidates or []),
                dependencies=[],
                execution_priority=1,
                depth=1,
                tenant_id=security_context.tenant_id,
                user_id=security_context.user_id,
            )
            return QueryDecompositionResult(
                decomposition_required=False,
                method="FALLBACK",
                reason=f"Decomposition validation failed ({'; '.join(val_errors)}); fell back to original query.",
                sub_queries=[fallback_sq],
                execution_waves=[["SQ-001"]],
                validation_passed=False,
                validation_errors=val_errors,
                confidence=0.60,
                fallback_applied=True,
            )

        return QueryDecompositionResult(
            decomposition_required=len(validated_subs) > 1,
            method=method,
            reason=reason,
            sub_queries=validated_subs,
            execution_waves=waves,
            validation_passed=True,
            validation_errors=[],
            confidence=0.92 if method in {"HYBRID", "RULE_BASED"} else 0.85,
        )
