"""Tenant scope guards ensuring retrieval plans never widen tenant boundaries."""
from typing import Dict, Any

from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext


def build_tenant_scope_filter(context: AuthenticatedContext) -> Dict[str, Any]:
    """Produces an immutable tenant + active-version filter for downstream retrieval."""
    return {
        "tenant_id": context.tenant_id,
        "user_id": context.user_id,
        "user_roles": list(context.user_roles),
        "group_ids": list(context.group_ids),
        "enforce_document_acl": context.enforce_document_acl,
        "is_active": True,
    }
