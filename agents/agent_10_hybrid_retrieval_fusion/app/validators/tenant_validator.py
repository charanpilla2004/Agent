"""Tenant, Knowledge Base & Server Identity Isolation Validator for Agent 10."""
from typing import List, Optional, Sequence, Tuple

from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import FusionTenantSecurityError
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import RawRetrievalCandidate


class TenantValidator:
    """Fail-closed enforcement of multi-tenant and knowledge-base isolation."""

    @staticmethod
    def verify_request_identity(
        request: HybridFusionRequest,
        *,
        verified_tenant_id: Optional[str] = None,
    ) -> str:
        req_tenant = request.tenant_id.strip()
        if not req_tenant:
            raise FusionTenantSecurityError("Missing tenant_id in fusion request.")
        if verified_tenant_id is not None and req_tenant != verified_tenant_id.strip():
            raise FusionTenantSecurityError(
                f"Tenant isolation violation: verified tenant '{verified_tenant_id}' != payload tenant '{req_tenant}'."
            )
        if not request.execution_context.enforce_tenant_isolation:
            # Security invariant: fusion config/context can never disable tenant isolation
            raise FusionTenantSecurityError("Tenant isolation cannot be disabled in fusion configuration.")
        return req_tenant

    @staticmethod
    def validate_candidates_tenant_and_kb(
        candidates: List[RawRetrievalCandidate],
        *,
        trusted_tenant_id: str,
        authorized_kb_ids: Sequence[str] = (),
        authorized_doc_ids: Sequence[str] = (),
        raise_on_cross_tenant: bool = True,
    ) -> Tuple[List[RawRetrievalCandidate], List[str]]:
        """Ensures zero cross-tenant or unauthorized KB/document chunks enter fusion."""
        auth_kbs = {k for k in authorized_kb_ids if k}
        auth_docs = {d for d in authorized_doc_ids if d}
        valid: List[RawRetrievalCandidate] = []
        violations: List[str] = []

        for c in candidates:
            if c.tenant_id != trusted_tenant_id:
                msg = f"Cross-tenant candidate '{c.chunk_id}' (tenant='{c.tenant_id}') rejected for '{trusted_tenant_id}'."
                if raise_on_cross_tenant:
                    raise FusionTenantSecurityError(msg)
                violations.append(msg)
                continue

            if auth_kbs and c.knowledge_base_id and c.knowledge_base_id not in auth_kbs:
                violations.append(f"Unauthorized KB '{c.knowledge_base_id}' rejected on chunk '{c.chunk_id}'.")
                continue

            if auth_docs and c.document_id not in auth_docs:
                violations.append(f"Unauthorized document '{c.document_id}' rejected on chunk '{c.chunk_id}'.")
                continue

            valid.append(c)

        return valid, violations
