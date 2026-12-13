"""Generation Strategy Selector (Single-Doc, Multi-Doc, Decomposed, Conflicted, Partial, Abstain)."""
from agents.agent_14_grounded_answer_generation.app.generation.multi_document_generator import (
    MultiDocumentGenerator,
)
from agents.agent_14_grounded_answer_generation.app.generation.single_document_generator import (
    SingleDocumentGenerator,
)
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
)


class GenerationStrategySelector:
    """Chooses the narrowest, safest prompt & synthesis strategy grounded in Agent 13 evidence."""

    @staticmethod
    def select(
        *,
        request: Agent14GenerateRequest,
        clean_evidence: list[ContextEvidenceItemInput],
        should_abstain: bool,
    ) -> str:
        if should_abstain or not clean_evidence:
            return "insufficient_evidence"
        if any(c.resolution_status == "UNRESOLVED" for c in request.conflicts):
            return "conflicted"
        if len(request.sub_questions) > 1:
            return "question_decomposition"
        if request.evidence_status.upper() == "PARTIAL_GENERATION":
            return "partial_answer"
        unique_docs = {e.document_id for e in clean_evidence}
        if len(unique_docs) > 1:
            return MultiDocumentGenerator.resolve_profile(request)
        return SingleDocumentGenerator.resolve_profile(request)
