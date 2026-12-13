"""Fail-Closed Tenant Validation Guard for Agent 15."""
from typing import Optional

from agents.agent_15_claim_verification.app.api.schemas.request import Agent15VerifyRequest
from agents.agent_15_claim_verification.app.config import settings
from agents.agent_15_claim_verification.app.exceptions import Agent15SecurityError


class TenantValidator:
    """Enforces trusted backend tenant identity before any claim or citation verification proceeds."""

    @staticmethod
    def validate_request_tenant(
        *,
        request: Agent15VerifyRequest,
        verified_tenant_id: Optional[str],
    ) -> str:
        eff = (verified_tenant_id or "").strip()
        if not eff:
            if settings.FAIL_CLOSED_ON_AUTH:
                raise Agent15SecurityError("Verified server-side tenant identity required; failing closed.")
            eff = request.tenant_id.strip()

        if eff != request.tenant_id.strip():
            raise Agent15SecurityError("Tenant identity mismatch blocked.")
        return eff
