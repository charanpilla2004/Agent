"""Fail-closed authentication context helpers for Agent 06."""
from agents.agent_06_query_intent_routing.app.schemas.request import Agent6Request, AuthenticatedContext


def build_authenticated_context(request: Agent6Request) -> AuthenticatedContext:
    """Extracts an immutable, server-verified AuthenticatedContext from the validated request.
    Never accepts or merges identity claims coming from LLM outputs.
    """
    return request.to_authenticated_context()


def enforce_unchanged_identity(
    original: AuthenticatedContext,
    tenant_id: str,
    user_id: str,
) -> tuple[str, str]:
    """Guarantees downstream sub-queries/plans retain exact server-verified tenant & user."""
    return original.tenant_id, original.user_id
