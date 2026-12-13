"""Module 12.1: RAG-Fusion Eligibility Detector."""
import re
from typing import Tuple

from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    IntentClassification,
    IntentType,
    QueryType,
    QueryTypeClassification,
    RetrievalRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import QueryDecompositionResult


_SYNONYM_TRIGGER_RE = re.compile(
    r"\b(controls?|requirements?|rules?|work[- ]?from[- ]?home|remote|wfh|security|authentication|"
    r"compliance|benefits?|guidelines?|procedures?|standards?|best\s+practices?|affect|impact)\b",
    re.IGNORECASE,
)


class FusionEligibilityDetector:
    """Decides when multi-query RAG-Fusion adds recall without wasting tokens on greetings/SQL."""

    @staticmethod
    def is_eligible(
        *,
        query: str,
        intent_res: IntentClassification,
        query_type_res: QueryTypeClassification,
        retrieval_req: RetrievalRequirement,
        decomp_res: QueryDecompositionResult,
    ) -> Tuple[bool, str]:
        if not settings.RAG_FUSION_ENABLED:
            return False, "RAG-Fusion disabled by configuration."

        # Strictly disable for greetings, conversational-only, pure SQL, pure API, or non-retrieval requests
        if intent_res.intent in {IntentType.GREETING, IntentType.CONVERSATION, IntentType.UNKNOWN}:
            return False, "RAG-Fusion skipped for greeting/conversational/unknown input."

        if not retrieval_req.requires_document_retrieval:
            return False, "RAG-Fusion skipped because no document retrieval is required."

        if query_type_res.query_type in {
            QueryType.CONVERSATIONAL_QUERY,
            QueryType.DATABASE_QUERY,
            QueryType.API_QUERY,
            QueryType.ACTION_QUERY,
        }:
            return False, f"RAG-Fusion skipped for query type '{query_type_res.query_type.value}'."

        # Enable when analytical, comparison, decomposed retrieval, or synonym/terminology ambiguity exists
        if decomp_res.decomposition_required:
            return True, "Decomposed retrieval sub-queries benefit from multi-formulation recall."

        if intent_res.intent in {IntentType.COMPARISON, IntentType.REPORT_GENERATION, IntentType.SUMMARIZATION}:
            return True, f"Analytical intent '{intent_res.intent.value}' benefits from broader evidence recall."

        if _SYNONYM_TRIGGER_RE.search(query) or len(query.split()) >= 7:
            return True, "Terminology/synonym phrasing or rich semantic query benefits from RAG-Fusion reformulations."

        # Simple direct policy lookup e.g. "What is our leave policy?" -> DIRECT_RETRIEVAL
        return False, "Simple direct lookup handled efficiently via single retrieval."
