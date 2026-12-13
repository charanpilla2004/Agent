"""Fail-Closed Multi-Tenant & KB Scope Enforcement for Agent 14."""
from typing import List, Optional, Set

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.exceptions import Agent14AuthorizationError
from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
)


class TenantIsolationGuard:
    """Verifies strict backend tenant identity matching & prevents cross-tenant evidence/citation leakage."""

    @staticmethod
    def enforce(
        *,
        request: Agent14GenerateRequest,
        verified_tenant_id: Optional[str],
    ) -> List[ContextEvidenceItemInput]:
        eff_tenant = (verified_tenant_id or "").strip()
        if not eff_tenant:
            if settings.FAIL_CLOSED_ON_AUTH:
                raise Agent14AuthorizationError("Verified tenant context required; failing closed.")
            eff_tenant = request.tenant_id.strip()

        if eff_tenant != request.tenant_id.strip():
            raise Agent14AuthorizationError("Request tenant_id does not match verified authentication scope.")

        allowed_kbs: Set[str] = {k.strip() for k in request.authorized_kb_ids if k and k.strip()}
        if request.knowledge_base_id and allowed_kbs and request.knowledge_base_id.strip() not in allowed_kbs:
            raise Agent14AuthorizationError("Requested knowledge_base_id is outside authorized KB scope.")

        for item in request.evidence:
            if item.tenant_id.strip() != eff_tenant:
                raise Agent14AuthorizationError(
                    "Cross-tenant evidence detected and blocked prior to LLM generation."
                )
            if allowed_kbs and item.knowledge_base_id and item.knowledge_base_id.strip() not in allowed_kbs:
                raise Agent14AuthorizationError(
                    f"Unauthorized knowledge base chunk '{item.chunk_id}' blocked prior to generation."
                )
        return list(request.evidence)
