"""Module 4: Document Retrieval Requirement Detector."""
import re
from typing import List, Optional

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    BusinessDomain,
    ClassificationMethod,
    ConversationSignal,
    DomainClassification,
    IntentClassification,
    IntentType,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


_GENERAL_KNOWLEDGE_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are)|explain\s+(?:what\s+)?|define\s+)\s*(?:artificial\s+intelligence|machine\s+learning|python|rag|kubernetes|http|json|a\s+neural\s+network)(?:\s+is)?[.?\s]*$",
    re.IGNORECASE,
)


class DocumentRequirementDetector:
    """Determines whether tenant-uploaded document retrieval is needed."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.llm = llm_client or StructuredLLMClient(enabled=settings.USE_LLM_CLASSIFICATION)

    def detect(
        self,
        *,
        query: str,
        intent_res: IntentClassification,
        domain_res: DomainClassification,
        conv_signal: ConversationSignal,
        has_sql_only: bool = False,
        has_api_only: bool = False,
    ) -> RetrievalRequirement:
        if intent_res.intent in {IntentType.GREETING, IntentType.CONVERSATION}:
            return RetrievalRequirement(
                requires_document_retrieval=False,
                reason="Greeting or conversational message does not require document retrieval.",
                confidence=0.97,
                method=ClassificationMethod.RULE_BASED,
            )

        if conv_signal.is_conversational_only and not conv_signal.is_follow_up:
            return RetrievalRequirement(
                requires_document_retrieval=False,
                reason="Conversational-only request requires no knowledge retrieval.",
                confidence=0.94,
                method=ClassificationMethod.RULE_BASED,
            )

        if conv_signal.is_follow_up and conv_signal.is_conversational_only:
            # e.g., "Explain that in simple words" after an earlier response
            return RetrievalRequirement(
                requires_document_retrieval=False,
                reason="User requested simplification/rephrasing of prior answer.",
                confidence=0.86,
                method=ClassificationMethod.CONVERSATION_CONTEXT,
            )

        signals = RuleClassifier.extract_signals(conv_signal.reconstructed_query or query)
        tenant_entities: List[str] = []
        if signals["has_tenant_possessive"]:
            tenant_entities.append("company_internal_reference")
        if signals["has_doc_signal"]:
            tenant_entities.append("document_or_policy_term")
        if domain_res.domain not in {BusinessDomain.GENERAL, BusinessDomain.UNKNOWN}:
            tenant_entities.append(f"domain:{domain_res.domain.value}")

        # Pure general-knowledge question without company/document indicators
        if _GENERAL_KNOWLEDGE_RE.match(query) and not signals["has_tenant_possessive"] and not signals["has_doc_signal"]:
            return RetrievalRequirement(
                requires_document_retrieval=False,
                reason="General encyclopedic concept question without company/document markers.",
                confidence=0.89,
                tenant_specific_entities=[],
                method=ClassificationMethod.RULE_BASED,
            )

        # Pure SQL / database metric query without document references
        if (has_sql_only or intent_res.intent in {IntentType.STRUCTURED_DATA_QUERY, IntentType.AGGREGATION}) and not signals["has_doc_signal"]:
            return RetrievalRequirement(
                requires_document_retrieval=False,
                reason="Structured database/metric query satisfied via SQL tool rather than unstructured documents.",
                confidence=0.90,
                tenant_specific_entities=tenant_entities,
                method=ClassificationMethod.RULE_BASED,
            )

        if has_api_only and not signals["has_doc_signal"]:
            return RetrievalRequirement(
                requires_document_retrieval=False,
                reason="Action/API request without document lookup requirement.",
                confidence=0.88,
                tenant_specific_entities=tenant_entities,
                method=ClassificationMethod.RULE_BASED,
            )

        if signals["has_doc_signal"] or signals["has_tenant_possessive"]:
            return RetrievalRequirement(
                requires_document_retrieval=True,
                reason="The query requests company-specific policy, contract, or uploaded document information.",
                confidence=0.96,
                tenant_specific_entities=tenant_entities,
                method=ClassificationMethod.RULE_BASED,
            )

        if conv_signal.is_follow_up and conv_signal.inherited_domain:
            return RetrievalRequirement(
                requires_document_retrieval=True,
                reason=f"Follow-up inherits prior '{conv_signal.inherited_domain}' document context.",
                confidence=0.88,
                tenant_specific_entities=tenant_entities,
                method=ClassificationMethod.CONVERSATION_CONTEXT,
            )

        # Optional LLM disambiguation for borderline enterprise queries
        if self.llm.is_available and intent_res.intent != IntentType.UNKNOWN:
            out = self.llm.generate_json(
                system_instruction=(
                    "Determine if the query requires searching internal tenant documents. "
                    "Return JSON: {\"requires_document_retrieval\": bool, \"reason\": str, \"confidence\": 0.0-1.0}."
                ),
                prompt=f"Query: {query}",
                max_output_tokens=140,
            )
            if out and isinstance(out.get("requires_document_retrieval"), bool):
                return RetrievalRequirement(
                    requires_document_retrieval=out["requires_document_retrieval"],
                    reason=str(out.get("reason") or "LLM semantic retrieval check."),
                    confidence=min(1.0, max(0.0, float(out.get("confidence", 0.80)))),
                    tenant_specific_entities=tenant_entities,
                    method=ClassificationMethod.LLM_SEMANTIC,
                )

        # Default safely to tenant retrieval for substantive enterprise questions
        requires = intent_res.intent in {
            IntentType.INFORMATION_RETRIEVAL,
            IntentType.SUMMARIZATION,
            IntentType.COMPARISON,
            IntentType.REPORT_GENERATION,
        }
        return RetrievalRequirement(
            requires_document_retrieval=requires,
            reason=(
                "Substantive enterprise query defaults to tenant document retrieval."
                if requires
                else "Insufficient evidence of document requirement."
            ),
            confidence=0.76 if requires else 0.55,
            tenant_specific_entities=tenant_entities,
            method=ClassificationMethod.HYBRID if requires else ClassificationMethod.FALLBACK,
        )
