"""Multi-Tenant Candidate & Security Metadata Validator for Agent 11."""
import math
from typing import List, Optional, Tuple

from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.exceptions import RerankSecurityError, RerankValidationError
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import (
    RerankCandidateInput,
    RerankRequest,
)


class CandidateValidator:
    """Validates request integrity, tenant isolation, KB/document authorization & size bounds."""

    @staticmethod
    def validate_request(
        request: RerankRequest,
        *,
        verified_tenant_id: Optional[str] = None,
    ) -> Tuple[List[RerankCandidateInput], List[str]]:
        if verified_tenant_id is not None and request.tenant_id.strip() != verified_tenant_id.strip():
            raise RerankSecurityError(
                f"Tenant isolation violation: verified tenant '{verified_tenant_id}' != request '{request.tenant_id}'."
            )

        if not request.original_query or not request.original_query.strip():
            raise RerankValidationError("original_query cannot be empty or whitespace.")

        if len(request.original_query) > settings.MAX_QUERY_CHARS:
            raise RerankValidationError(
                f"Query length {len(request.original_query)} exceeds MAX_QUERY_CHARS={settings.MAX_QUERY_CHARS}."
            )

        if len(request.candidates) > settings.MAX_CANDIDATES:
            raise RerankValidationError(
                f"Candidate count {len(request.candidates)} exceeds MAX_CANDIDATES={settings.MAX_CANDIDATES}."
            )

        auth_kbs = {k for k in request.knowledge_base_ids if k}
        auth_docs = {d for d in request.authorized_document_ids if d}
        valid: List[RerankCandidateInput] = []
        warnings: List[str] = []

        for c in request.candidates:
            # Strict fail-closed cross-tenant rejection
            if c.tenant_id != request.tenant_id:
                raise RerankSecurityError(
                    f"Cross-tenant candidate '{c.chunk_id}' (tenant='{c.tenant_id}') blocked for '{request.tenant_id}'."
                )

            if auth_kbs and c.knowledge_base_id and c.knowledge_base_id not in auth_kbs:
                warnings.append(f"Blocked candidate '{c.chunk_id}' from unauthorized KB '{c.knowledge_base_id}'.")
                continue

            if auth_docs and c.document_id not in auth_docs:
                warnings.append(f"Blocked candidate '{c.chunk_id}' from unauthorized document '{c.document_id}'.")
                continue

            if not c.text or not c.text.strip():
                warnings.append(f"Skipped empty-text candidate '{c.chunk_id}'.")
                continue

            if math.isnan(c.fusion_score) or math.isinf(c.fusion_score):
                warnings.append(f"Skipped candidate '{c.chunk_id}' with non-finite fusion_score.")
                continue

            valid.append(c)

        return valid, warnings
