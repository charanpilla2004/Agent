"""Request Intake & Boundary Validator for Agent 8 Dense Retrieval."""
from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import DenseRetrievalRequest
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.exceptions import DenseAccessDeniedError, DenseValidationError

_SUPPORTED_MODES = {"dense", "hybrid", "multi_hop", "rag_fusion"}


class RequestValidator:
    """Validates incoming retrieval contracts and rejects malformed or unsafe inputs."""

    @staticmethod
    def validate(request: DenseRetrievalRequest) -> DenseRetrievalRequest:
        if not request.tenant_id or not request.tenant_id.strip():
            raise DenseAccessDeniedError("Missing tenant_id: unrestricted vector search is forbidden.")

        if not request.user_id or not request.user_id.strip():
            raise DenseAccessDeniedError("Missing user_id: unauthenticated retrieval is forbidden.")

        if not request.queries:
            raise DenseValidationError("At least one query is required for dense retrieval.")

        if len(request.queries) > settings.MAX_QUERIES_PER_REQUEST:
            raise DenseValidationError(
                f"Query count {len(request.queries)} exceeds MAX_QUERIES_PER_REQUEST ({settings.MAX_QUERIES_PER_REQUEST})."
            )

        mode_low = (request.retrieval_preferences.mode or "Dense").strip().lower()
        if mode_low not in _SUPPORTED_MODES:
            raise DenseValidationError(
                f"Unsupported retrieval mode '{request.retrieval_preferences.mode}' for dense retrieval."
            )

        if request.retrieval_preferences.top_k > settings.MAX_TOP_K:
            raise DenseValidationError(
                f"Requested top_k={request.retrieval_preferences.top_k} exceeds MAX_TOP_K={settings.MAX_TOP_K}."
            )

        for q in request.queries:
            if len(q.text) > settings.MAX_QUERY_CHARS:
                raise DenseValidationError(
                    f"Query '{q.query_id}' exceeds MAX_QUERY_CHARS ({settings.MAX_QUERY_CHARS})."
                )

        # Reject attempts to tamper with security metadata filters from client payload
        for forbidden_key in ("tenant_id", "user_id", "is_active"):
            if forbidden_key in request.metadata_filters:
                val = request.metadata_filters[forbidden_key]
                if forbidden_key == "tenant_id" and str(val).strip() != request.tenant_id:
                    raise DenseAccessDeniedError("Client metadata_filters cannot override tenant_id.")
                if forbidden_key == "is_active" and val is False:
                    raise DenseAccessDeniedError("Client metadata_filters cannot bypass active document filtering.")

        return request
