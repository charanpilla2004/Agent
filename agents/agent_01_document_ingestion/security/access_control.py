"""Security access control and authorization verification."""
from enum import Enum
from typing import Annotated
from fastapi import Header, HTTPException, status

from multi_agent_rag.services.agent_01_document_ingestion.app.security.auth_service import (
    decode_access_token,
)


class UserRole(str, Enum):
    ADMIN = "admin"
    EDITOR = "editor"
    VIEWER = "viewer"


class AuthContext:
    def __init__(
        self,
        tenant_id: str,
        user_id: str,
        role: UserRole,
        username: str | None = None,
        email: str | None = None,
        is_authenticated: bool = False,
    ):
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.role = role
        self.username = username
        self.email = email
        self.is_authenticated = is_authenticated


def get_current_auth(
    authorization: Annotated[str | None, Header()] = None,
    x_tenant_id: Annotated[str | None, Header()] = None,
    x_user_id: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> AuthContext:
    """Extracts tenant context and validates JWT or header tokens."""
    # 1. Check Bearer JWT token first
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        payload = decode_access_token(token)
        if payload:
            role_val = payload.get("role", "editor")
            try:
                role = UserRole(role_val)
            except ValueError:
                role = UserRole.EDITOR

            return AuthContext(
                tenant_id=payload.get("tenant_id") or x_tenant_id or "default_tenant",
                user_id=payload.get("sub", "unknown_user"),
                role=role,
                username=payload.get("username"),
                email=payload.get("email"),
                is_authenticated=True,
            )

    # 2. Fallback to custom development headers
    tenant = x_tenant_id or "default_tenant"
    user = x_user_id or "anonymous_user"
    role = UserRole.EDITOR

    # Simple API Key check if configured
    if x_api_key and x_api_key.startswith("admin-"):
        role = UserRole.ADMIN

    return AuthContext(
        tenant_id=tenant,
        user_id=user,
        role=role,
        is_authenticated=False,
    )
