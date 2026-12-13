"""Security access control and authorization verification."""
from enum import Enum
from typing import Annotated
from fastapi import Header, HTTPException, Request, status

from multi_agent_rag.services.agent_01_document_ingestion.app.security.auth_service import (
    decode_access_token,
)


class UserRole(str, Enum):
    SUPER_ADMIN = "super_admin"
    ADMIN = "admin"
    USER = "user"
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
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
    x_tenant_id: Annotated[str | None, Header()] = None,
    x_user_id: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> AuthContext:
    """Extracts tenant context and enforces verified business-tenant & role binding."""
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif request and request.cookies.get("auth_token"):
        token = request.cookies.get("auth_token")

    if token:
        payload = decode_access_token(token)
        if payload:
            token_tenant = payload.get("tenant_id") or ""
            role_val = str(payload.get("role", "user")).lower()
            try:
                role = UserRole(role_val)
            except ValueError:
                role = UserRole.USER

            # Super Admins may inspect any requested tenant; Admins and Users are locked to their company tenant
            if role == UserRole.SUPER_ADMIN:
                effective_tenant = x_tenant_id or token_tenant
            else:
                if x_tenant_id and x_tenant_id != token_tenant:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=f"Cross-tenant access denied. Account is restricted to business tenant '{token_tenant}'.",
                    )
                effective_tenant = token_tenant

            return AuthContext(
                tenant_id=effective_tenant,
                user_id=payload.get("sub", "unknown_user"),
                role=role,
                username=payload.get("username"),
                email=payload.get("email"),
                is_authenticated=True,
            )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Please sign in to access your company workspace.",
        headers={"WWW-Authenticate": "Bearer"},
    )
