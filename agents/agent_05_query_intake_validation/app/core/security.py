"""Security helpers: fail-closed JWT token verification and spoof-resistant client IP resolution."""
from dataclasses import dataclass
import hashlib
from typing import Optional
from fastapi import Request
from sqlalchemy.orm import Session

from backend.security.auth_service import decode_access_token
from database.repositories.user_repository import UserRepository
from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.exceptions import (
    AuthenticationError,
    DependencyUnavailableError,
)
from agents.agent_05_query_intake_validation.app.core.metrics import (
    AUTH_FAILURES_TOTAL,
    DEPENDENCY_FAILURES_TOTAL,
)


@dataclass(frozen=True)
class AuthenticatedIdentity:
    """Verified immutable identity derived strictly from server-verified auth & DB user."""

    user_id: str
    tenant_id: str
    role: str
    username: Optional[str] = None
    email: Optional[str] = None
    auth_method: str = "bearer_jwt"
    group_ids: tuple[str, ...] = ()


def extract_bearer_or_cookie_token(request: Request) -> tuple[Optional[str], str]:
    """Extracts Bearer token from Authorization header, or auth_token cookie if allowed."""
    auth_header = request.headers.get("authorization")
    if auth_header:
        parts = auth_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip(), "bearer_jwt"
        AUTH_FAILURES_TOTAL.labels(reason="malformed_auth_header").inc()
        raise AuthenticationError(
            code="INVALID_TOKEN",
            message="Invalid Authorization header format. Expected 'Bearer <token>'.",
        )

    if settings.ALLOW_COOKIE_AUTH:
        cookie_token = request.cookies.get("auth_token")
        if cookie_token and cookie_token.strip():
            return cookie_token.strip(), "cookie_jwt"

    return None, "none"


def verify_user_identity(request: Request, db_session: Session) -> AuthenticatedIdentity:
    """Verifies JWT signature/expiry and validates active user & tenant against database.
    Never trusts frontend-supplied X-Tenant-ID or X-User-ID headers.
    """
    token, auth_method = extract_bearer_or_cookie_token(request)
    if not token:
        AUTH_FAILURES_TOTAL.labels(reason="missing_token").inc()
        raise AuthenticationError(
            code="AUTHENTICATION_REQUIRED",
            message="Authentication token is required.",
        )

    payload = decode_access_token(token)
    if not payload:
        AUTH_FAILURES_TOTAL.labels(reason="invalid_or_expired_token").inc()
        raise AuthenticationError(
            code="INVALID_OR_EXPIRED_TOKEN",
            message="Authentication token is invalid or has expired.",
        )

    token_user_id = payload.get("sub")
    token_tenant_id = payload.get("tenant_id")
    if not token_user_id or not token_tenant_id:
        AUTH_FAILURES_TOTAL.labels(reason="incomplete_claims").inc()
        raise AuthenticationError(
            code="INVALID_TOKEN_CLAIMS",
            message="Authentication token is missing required identity claims.",
        )

    # Verify caller exists and is active in database (fail closed on DB failure)
    try:
        user_repo = UserRepository(db_session)
        user = user_repo.get_by_id(str(token_user_id))
    except Exception as exc:
        DEPENDENCY_FAILURES_TOTAL.labels(dependency="database").inc()
        raise DependencyUnavailableError(
            code="AUTH_STORE_UNAVAILABLE",
            message="Unable to verify user account status.",
        ) from exc

    if not user:
        AUTH_FAILURES_TOTAL.labels(reason="user_not_found").inc()
        raise AuthenticationError(
            code="USER_NOT_FOUND",
            message="Authenticated user account does not exist.",
        )

    if not user.is_active:
        AUTH_FAILURES_TOTAL.labels(reason="user_inactive").inc()
        raise AuthenticationError(
            code="USER_INACTIVE",
            message="Authenticated user account is deactivated.",
        )

    # Ensure token tenant matches persisted user tenant
    if str(user.tenant_id) != str(token_tenant_id):
        AUTH_FAILURES_TOTAL.labels(reason="tenant_claim_mismatch").inc()
        raise AuthenticationError(
            code="TENANT_CLAIM_MISMATCH",
            message="Token tenant claim does not match account tenant membership.",
        )

    raw_groups = payload.get("groups") or []
    groups = tuple(str(g) for g in raw_groups) if isinstance(raw_groups, list) else ()

    return AuthenticatedIdentity(
        user_id=str(user.id),
        tenant_id=str(user.tenant_id),
        role=str(user.role).lower(),
        username=user.username,
        email=user.email,
        auth_method=auth_method,
        group_ids=groups,
    )


def resolve_client_ip(request: Request) -> str:
    """Resolves trusted client IP, ignoring spoofed forwarding headers from untrusted peers."""
    peer_ip = request.client.host if request.client and request.client.host else "unknown"
    if settings.TRUST_PROXY_HEADERS and peer_ip in settings.trusted_proxy_ips_set:
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            first_hop = forwarded_for.split(",")[0].strip()
            if first_hop:
                return first_hop
        real_ip = request.headers.get("x-real-ip")
        if real_ip and real_ip.strip():
            return real_ip.strip()
    return peer_ip


def hash_ip(ip_address: str) -> str:
    """One-way truncated SHA-256 hash for privacy-safe IP logging/metadata."""
    return hashlib.sha256(ip_address.encode("utf-8")).hexdigest()[:16]
