"""Multi-Document Synthesis, Conflict Preservation & Version/Currency Context Helper."""
from typing import Dict, List

from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
)


class MultiDocumentGenerator:
    """Groups evidence by source document/version & detects multi-document comparison/conflict profiles."""

    @staticmethod
    def group_by_document(evidence: List[ContextEvidenceItemInput]) -> Dict[str, List[ContextEvidenceItemInput]]:
        grouped: Dict[str, List[ContextEvidenceItemInput]] = {}
        for item in evidence:
            grouped.setdefault(item.document_id, []).append(item)
        return grouped

    @staticmethod
    def resolve_profile(request: Agent14GenerateRequest) -> str:
        if any(c.resolution_status == "UNRESOLVED" for c in request.conflicts):
            return "conflicted"
        low_q = (request.original_query or "").lower()
        if any(w in low_q for w in ("compare", "difference", "versus", "vs", "changes between")):
            return "comparison"
        return "multi_document"
