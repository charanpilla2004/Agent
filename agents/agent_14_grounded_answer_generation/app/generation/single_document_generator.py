"""Single-Document Grounded Answer Helper."""
from agents.agent_14_grounded_answer_generation.app.models.request_models import Agent14GenerateRequest


class SingleDocumentGenerator:
    """Selects prompt profile & context framing tailored to verified single-document answers."""

    @staticmethod
    def resolve_profile(request: Agent14GenerateRequest) -> str:
        low_q = (request.original_query or "").lower()
        if any(w in low_q for w in ("summarize", "summary", "overview")):
            return "summarization"
        req_profile = (request.generation_config.task_profile or "").lower()
        if req_profile in ("policy_answer", "summarization"):
            return req_profile
        return "single_document"
