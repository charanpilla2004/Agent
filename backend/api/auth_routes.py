"""Authentication, User Registration, and Session API Routes."""
import hmac
import json
import os
import re
import secrets
from datetime import datetime, timezone
from urllib.parse import quote
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models import BusinessTenantModel, UserSessionModel
from database.repositories.user_repository import UserRepository as RootUserRepository
from multi_agent_rag.services.agent_01_document_ingestion.app.dependencies import (
    get_auth,
    get_db,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.auth_schema import (
    DemoUserItem,
    TokenResponse,
    UserLoginRequest,
    UserResponse,
    UserSignUpRequest,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.access_control import (
    AuthContext,
    UserRole,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.auth_service import (
    create_access_token,
    decode_access_token,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import UserModel
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.user_repository import (
    UserRepository,
)

router = APIRouter(prefix="/auth", tags=["Authentication & Identity"])


def _slugify_tenant(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return slug[:64]


@router.post(
    "/signup",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register New User Account",
)
async def signup(payload: UserSignUpRequest, response: Response, db: Session = Depends(get_db)):
    """Registers a new user and issues a signed JWT access token."""
    repo = UserRepository(db)
    logger.info("Sign-up request received for username '%s' and email '%s'", payload.username, payload.email)

    # 1. Validate username uniqueness
    if repo.get_by_username(payload.username):
        logger.warning("Sign-up rejected: username '%s' already exists in database", payload.username)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{payload.username}' is already registered.",
        )

    # 2. Validate email uniqueness
    if repo.get_by_email(payload.email):
        logger.warning("Sign-up rejected: email '%s' already exists in database", payload.email)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Email '{payload.email}' is already registered.",
        )

    # 2b. Enforce role & business-tenant rules on signup
    sync_sess = getattr(db, "_sync", None) or getattr(db, "sync_session", None) or db
    account_type = (payload.account_type or "company_admin").strip().lower()
    if account_type not in {"company_admin", "tenant_user", "super_admin"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="account_type must be 'company_admin', 'tenant_user', or 'super_admin'.",
        )

    if account_type == "super_admin":
        existing_super_admins = sync_sess.scalars(
            select(UserModel).where(UserModel.role == UserRole.SUPER_ADMIN.value)
        ).all()
        configured_key = os.getenv("SUPER_ADMIN_SETUP_KEY", "")
        if existing_super_admins:
            provided_key = (payload.super_admin_key or "").strip()
            if not configured_key or not provided_key or not hmac.compare_digest(provided_key, configured_key):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="A Platform Super Admin already exists. A valid SUPER_ADMIN_SETUP_KEY is required to register another.",
                )
        elif configured_key:
            provided_key = (payload.super_admin_key or "").strip()
            if not provided_key or not hmac.compare_digest(provided_key, configured_key):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Valid SUPER_ADMIN_SETUP_KEY is required.",
                )
        target_tenant = "platform_admin"
        assigned_role = UserRole.SUPER_ADMIN.value
    else:
        raw_tenant_source = (payload.tenant_id or "").strip() or (payload.company_name or "").strip()
        if not raw_tenant_source:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A business/company name or workspace tenant ID is required.",
            )

        target_tenant = _slugify_tenant(raw_tenant_source)
        if len(target_tenant) < 2 or target_tenant == "platform_admin":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid business workspace identifier.",
            )

        existing_tenant = sync_sess.scalars(
            select(BusinessTenantModel).where(BusinessTenantModel.tenant_id == target_tenant)
        ).first()
        existing_tenant_user = sync_sess.scalars(
            select(UserModel).where(UserModel.tenant_id == target_tenant)
        ).first()

        if account_type == "tenant_user":
            if not (existing_tenant or existing_tenant_user):
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Company workspace '{target_tenant}' does not exist.",
                )
            expected_code = existing_tenant.invite_code if existing_tenant else None
            provided_code = (payload.invite_code or "").strip()
            if not expected_code or not provided_code or not hmac.compare_digest(provided_code, expected_code):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Invalid or missing company invite code for workspace '{target_tenant}'.",
                )
            assigned_role = UserRole.USER.value
        else:
            # company_admin registration
            if existing_tenant or existing_tenant_user:
                expected_code = existing_tenant.invite_code if existing_tenant else None
                provided_code = (payload.invite_code or "").strip()
                if not expected_code or not provided_code or not hmac.compare_digest(provided_code, expected_code):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=f"Company workspace '{target_tenant}' already exists. Provide a valid company invite code or register a new company workspace.",
                    )
                assigned_role = UserRole.USER.value
            else:
                company_display = (payload.company_name or payload.tenant_id or target_tenant).strip()
                generated_invite = f"{target_tenant.upper()[:8]}-{secrets.token_hex(3).upper()}"
                sync_sess.add(
                    BusinessTenantModel(
                        tenant_id=target_tenant,
                        company_name=company_display,
                        invite_code=generated_invite,
                        is_active=True,
                    )
                )
                sync_sess.commit()
                assigned_role = UserRole.ADMIN.value

    # 3. Create user in database bound strictly to verified target_tenant
    try:
        user = repo.create_user(
            username=payload.username,
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            tenant_id=target_tenant,
            role=assigned_role,
        )
        logger.info("Successfully persisted new user '%s' (ID: %s, tenant: %s) into SQLite DB", user.username, user.id, user.tenant_id)
    except Exception as e:
        logger.error("Failed to create user in database: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create user account. Please try again.",
        )

    # 4. Generate JWT token
    token = create_access_token({
        "sub": user.id,
        "username": user.username,
        "email": user.email,
        "tenant_id": user.tenant_id,
        "role": user.role,
    })

    user_resp = UserResponse.model_validate(user)
    # Set cookies for multi-tab resilience (quote Pydantic JSON string to support datetimes and header safety)
    response.set_cookie(key="auth_token", value=token, max_age=86400, path="/", samesite="lax")
    response.set_cookie(key="auth_user", value=quote(user_resp.model_dump_json()), max_age=86400, path="/", samesite="lax")

    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in_hours=24,
        user=user_resp,
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate User & Issue Token",
)
async def login(payload: UserLoginRequest, response: Response, db: Session = Depends(get_db)):
    """Authenticates credentials against SQLite users table and returns a signed access token."""
    repo = UserRepository(db)
    logger.info("Auth request for '%s': querying SQLite database 'users' table...", payload.username_or_email)

    user = repo.authenticate(payload.username_or_email, payload.password)
    if not user:
        logger.warning("Auth FAILED for '%s': invalid credentials or user not found in DB", payload.username_or_email)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username/email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    logger.info("Auth SUCCESS for user '%s' (ID: %s, role: %s, tenant: %s) verified directly from database", user.username, user.id, user.role, user.tenant_id)
    token = create_access_token({
        "sub": user.id,
        "username": user.username,
        "email": user.email,
        "tenant_id": user.tenant_id,
        "role": user.role,
    })

    user_resp = UserResponse.model_validate(user)
    # Set cookies for multi-tab resilience (quote Pydantic JSON string to support datetimes and header safety)
    response.set_cookie(key="auth_token", value=token, max_age=86400, path="/", samesite="lax")
    response.set_cookie(key="auth_user", value=quote(user_resp.model_dump_json()), max_age=86400, path="/", samesite="lax")

    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in_hours=24,
        user=user_resp,
    )


@router.get(
    "/setup-status",
    summary="Check Platform Bootstrap & Tenant Counts",
)
async def get_setup_status(db: Session = Depends(get_db)):
    """Returns safe platform bootstrap counts without leaking user accounts or credentials."""
    sync_sess = getattr(db, "_sync", None) or getattr(db, "sync_session", None) or db
    total_users = sync_sess.scalar(select(func.count()).select_from(UserModel)) or 0
    total_tenants = sync_sess.scalar(select(func.count()).select_from(BusinessTenantModel)) or 0
    super_admin_count = (
        sync_sess.scalar(
            select(func.count()).select_from(UserModel).where(UserModel.role == UserRole.SUPER_ADMIN.value)
        )
        or 0
    )
    return {
        "has_super_admin": super_admin_count > 0,
        "total_tenants": int(total_tenants),
        "total_users": int(total_users),
        "super_admin_key_required": bool(os.getenv("SUPER_ADMIN_SETUP_KEY")) or super_admin_count > 0,
    }


@router.get(
    "/db-status",
    summary="Inspect Database Authentication Table Status",
)
async def get_db_auth_status(db: Session = Depends(get_db)):
    """Provides verification of database connectivity and counts without exposing user directories."""
    sync_sess = getattr(db, "_sync", None) or getattr(db, "sync_session", None) or db
    total_users = sync_sess.scalar(select(func.count()).select_from(UserModel)) or 0
    total_tenants = sync_sess.scalar(select(func.count()).select_from(BusinessTenantModel)) or 0
    return {
        "status": "connected",
        "storage_backend": "SQLite Relational Database",
        "database_file": "storage_data/ingestion.db",
        "table_name": "users",
        "total_users_in_db": int(total_users),
        "total_tenants_in_db": int(total_tenants),
    }


@router.get(
    "/me",
    response_model=UserResponse,
    summary="Get Current Authenticated User Profile",
)
async def get_current_user_profile(
    auth: AuthContext = Depends(get_auth),
    db: Session = Depends(get_db),
):
    """Retrieves profile of the caller verified by Bearer JWT."""
    if not auth.is_authenticated or auth.user_id == "anonymous_user":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please log in.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    repo = UserRepository(db)
    user = repo.get_by_id(auth.user_id)
    if not user:
        # Fallback to username lookup
        if auth.username:
            user = repo.get_by_username(auth.username)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User record not found in system.",
        )

    return UserResponse.model_validate(user)


@router.post(
    "/logout",
    summary="Sign Out / Terminate Session",
)
async def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    """Clears auth cookies and revokes any active server-side user sessions for the caller."""
    token = None
    auth_hdr = request.headers.get("authorization")
    if auth_hdr and auth_hdr.lower().startswith("bearer "):
        token = auth_hdr[7:].strip()
    elif request.cookies.get("auth_token"):
        token = request.cookies.get("auth_token")

    if token:
        payload = decode_access_token(token)
        if payload and payload.get("sub") and payload.get("tenant_id"):
            sync_sess = getattr(db, "_sync", None) or getattr(db, "sync_session", None) or db
            try:
                active_sessions = sync_sess.scalars(
                    select(UserSessionModel).where(
                        UserSessionModel.user_id == str(payload["sub"]),
                        UserSessionModel.tenant_id == str(payload["tenant_id"]),
                        UserSessionModel.is_revoked.is_(False),
                    )
                ).all()
                now = datetime.now(timezone.utc)
                for s in active_sessions:
                    s.is_revoked = True
                    s.is_active = False
                    s.revoked_at = now
                if active_sessions:
                    sync_sess.commit()
            except Exception as exc:
                logger.warning("Logout session revocation warning: %s", exc)

    response.delete_cookie(key="auth_token", path="/")
    response.delete_cookie(key="auth_user", path="/")
    return {"message": "Logged out successfully", "status": "ok"}


@router.get(
    "/demo-accounts",
    response_model=list[DemoUserItem],
    summary="Demo accounts removed (returns empty list)",
)
async def get_demo_accounts():
    """Static demo accounts have been removed by platform policy."""
    return []

