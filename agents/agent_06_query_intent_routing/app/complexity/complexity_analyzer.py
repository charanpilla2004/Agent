"""Module 10: Deterministic Query Complexity Analyzer with configurable weights."""
import re
from typing import Dict

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    DatabaseRequirement,
    DomainClassification,
    IntentClassification,
    IntentType,
    MultiDocumentRequirement,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import RAGFusionPlan
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    ComplexityLevel,
    ComplexityResult,
    KnowledgeBaseResolution,
)


_CALCULATION_RE = re.compile(r"\b(calculate|percentage|ratio|delta|growth\s+rate|variance|difference\s+in)\b", re.IGNORECASE)


class ComplexityAnalyzer:
    """Computes deterministic weighted complexity scores across 13 query dimensions."""

    @staticmethod
    def analyze(
        *,
        query: str,
        intent_res: IntentClassification,
        domain_res: DomainClassification,
        retrieval_req: RetrievalRequirement,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        multi_doc_req: MultiDocumentRequirement,
        decomp_res: QueryDecompositionResult | None = None,
        fusion_plan: RAGFusionPlan | None = None,
        kb_res: KnowledgeBaseResolution | None = None,
    ) -> ComplexityResult:
        if intent_res.intent in {IntentType.GREETING, IntentType.CONVERSATION}:
            return ComplexityResult(
                level=ComplexityLevel.SIMPLE,
                score=5.0,
                factor_breakdown={"conversational_base": 5.0},
                estimated_execution_steps=1,
            )

        signals = RuleClassifier.extract_signals(query)
        factors: Dict[str, float] = {}

        sub_count = len(decomp_res.sub_queries) if (decomp_res and decomp_res.sub_queries) else (2 if signals["has_comparison"] else 1)
        if sub_count > 1:
            factors["sub_questions"] = round(min(25.0, (sub_count - 1) * (settings.WEIGHT_SUBQUESTION * 0.65)), 2)

        doc_scope = multi_doc_req.estimated_document_scope
        if doc_scope > 1:
            factors["multiple_documents"] = round(min(20.0, (doc_scope - 1) * settings.WEIGHT_DOCUMENT_SCOPE * 0.6), 2)

        kb_count = len(kb_res.knowledge_base_ids) if kb_res else 1
        if kb_count > 1:
            factors["knowledge_bases"] = round(min(15.0, (kb_count - 1) * settings.WEIGHT_KB_SCOPE), 2)

        dom_count = max(1, len(multi_doc_req.target_domains))
        if dom_count > 1:
            factors["multiple_domains"] = round(min(16.0, (dom_count - 1) * settings.WEIGHT_DOMAIN), 2)

        if db_req.requires_database_query:
            factors["sql_requirement"] = settings.WEIGHT_SQL_REQUIRED
        if api_req.requires_api_call:
            factors["api_requirement"] = settings.WEIGHT_API_REQUIRED
        if db_req.aggregations or signals["has_aggregation"]:
            factors["aggregation"] = settings.WEIGHT_AGGREGATION
        if intent_res.intent == IntentType.COMPARISON or signals["has_comparison"]:
            factors["comparison"] = settings.WEIGHT_COMPARISON
        if _CALCULATION_RE.search(query):
            factors["calculation"] = settings.WEIGHT_CALCULATION
        if multi_doc_req.requires_evidence_aggregation:
            factors["cross_document_reasoning"] = settings.WEIGHT_CROSS_DOC
        if decomp_res and decomp_res.decomposition_required:
            factors["decomposition"] = settings.WEIGHT_DECOMPOSITION
        if (fusion_plan and fusion_plan.rag_fusion_required) or (retrieval_req.requires_document_retrieval and (db_req.requires_database_query or api_req.requires_api_call)):
            factors["hybrid_or_fusion_retrieval"] = settings.WEIGHT_HYBRID_RETRIEVAL

        # Baseline substantive cost
        if not factors:
            factors["single_retrieval_base"] = 18.0 if retrieval_req.requires_document_retrieval else 10.0

        score = round(min(100.0, sum(factors.values())), 2)
        if score < 25.0:
            level = ComplexityLevel.SIMPLE
        elif score < 50.0:
            level = ComplexityLevel.MODERATE
        elif score < 78.0:
            level = ComplexityLevel.COMPLEX
        else:
            level = ComplexityLevel.ADVANCED

        steps = max(1, sub_count + (1 if (fusion_plan and fusion_plan.rag_fusion_required) else 0) + (1 if db_req.requires_database_query else 0))

        return ComplexityResult(
            level=level,
            score=score,
            factor_breakdown=factors,
            estimated_execution_steps=steps,
        )
