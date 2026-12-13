"""FastAPI dependencies for Agent 06 enforcing fail-closed server-side authentication."""
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_06_query_intent_routing.app.schemas.request import Agent6Request


def verify_request_identity_match(
    payload: Agent6Request,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
) -> Agent6Request:
    """Never allows caller or LLM payload to spoof another tenant_id or user_id."""
    if identity.role != "super_admin":
        if payload.tenant_id != identity.tenant_id or payload.user_id != identity.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Authenticated identity mismatch: tenant_id and user_id must match verified credentials.",
            )
        return payload.model_copy(
            update={
                "tenant_id": identity.tenant_id,
                "user_id": identity.user_id,
                "user_roles": [identity.role],
                "group_ids": list(identity.group_ids),
            }
        )
    return payload


__all__ = ["get_sync_db", "require_authenticated_identity", "verify_request_identity_match"]
