"""Module 11.1: Deterministic Query Decomposition Detector."""
import re
from typing import Tuple

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    DatabaseRequirement,
    DomainClassification,
    IntentClassification,
    IntentType,
    MultiDocumentRequirement,
)


_LIST_OF_TOPICS_RE = re.compile(
    r"\b([a-zA-Z0-9\- ]{3,35}),\s+([a-zA-Z0-9\- ]{3,35}),?\s+and\s+([a-zA-Z0-9\- ]{3,45})\b",
    re.IGNORECASE,
)
_DUAL_AND_CLAUSE_RE = re.compile(
    r"\b(?:and\s+explain|and\s+also|as\s+well\s+as|and\s+how|and\s+what|;\s*)\b",
    re.IGNORECASE,
)


class DecompositionDetector:
    """Determines whether a query requires multi-step or multi-entity decomposition."""

    @staticmethod
    def should_decompose(
        *,
        query: str,
        intent_res: IntentClassification,
        domain_res: DomainClassification,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        multi_doc_req: MultiDocumentRequirement,
    ) -> Tuple[bool, str]:
        if not settings.QUERY_DECOMPOSITION_ENABLED:
            return False, "Query decomposition disabled by configuration."

        if intent_res.intent in {IntentType.GREETING, IntentType.CONVERSATION, IntentType.UNKNOWN}:
            return False, "Conversational or unknown input does not require decomposition."

        signals = RuleClassifier.extract_signals(query)

        # 1. Explicit comparison or multi-version query (e.g. 2024 and 2025)
        if signals["has_comparison"] or len({y.lower() for y in signals["years_or_versions"]}) >= 2:
            return True, "Comparison or multi-version requirement benefits from parallel evidence sub-queries."

        # 2. Hybrid query requiring both document retrieval AND structured SQL/API
        if (db_req.requires_database_query or api_req.requires_api_call) and signals["has_doc_signal"]:
            return True, "Hybrid query spans structured execution and document retrieval."

        # 3. Multiple distinct question marks or multi-clause instructions
        if query.count("?") >= 2 or _DUAL_AND_CLAUSE_RE.search(query):
            return True, "Multiple questions or chained analytical clauses detected."

        # 4. Comma-separated multi-topic enumeration (e.g. recruitment, onboarding, and employee retention)
        if _LIST_OF_TOPICS_RE.search(query):
            return True, "Multiple distinct topics/entities requested in a single query."

        # 5. Cross-domain synthesis
        high_alt_domains = [a for a in domain_res.alternative_domains if a.confidence >= 0.72]
        if high_alt_domains and multi_doc_req.requires_multiple_documents:
            return True, "Cross-domain multi-document query requires per-domain sub-queries."

        return False, "Single atomic query; decomposition skipped."
