"""Authentication, User Registration, and Session API Routes."""
import json
from urllib.parse import quote
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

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
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import UserModel
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.user_repository import (
    UserRepository,
)

router = APIRouter(prefix="/auth", tags=["Authentication & Identity"])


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

    # 3. Create user in database
    try:
        user = repo.create_user(
            username=payload.username,
            email=payload.email,
            password=payload.password,
            full_name=payload.full_name,
            tenant_id=payload.tenant_id or "default_tenant",
            role=UserRole.EDITOR.value,
        )
        logger.info("Successfully persisted new user '%s' (ID: %s) into SQLite DB", user.username, user.id)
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
    "/db-status",
    summary="Inspect Database Authentication Table and Stored Users",
)
async def get_db_auth_status(db: Session = Depends(get_db)):
    """Provides verification that accounts are loaded directly from SQLite database."""
    repo = UserRepository(db)
    stmt = select(UserModel).order_by(UserModel.created_at.desc())
    users = repo.session.scalars(stmt).all()
    return {
        "status": "connected",
        "storage_backend": "SQLite Relational Database",
        "database_file": "storage_data/ingestion.db",
        "table_name": "users",
        "total_users_in_db": len(users),
        "accounts": [
            {
                "id": u.id,
                "username": u.username,
                "email": u.email,
                "full_name": u.full_name,
                "tenant_id": u.tenant_id,
                "role": u.role,
                "is_active": u.is_active,
                "created_at": u.created_at.isoformat() if u.created_at else None,
                "last_login": u.last_login.isoformat() if u.last_login else None,
            }
            for u in users
        ],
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
async def logout():
    """Client handles clearing localStorage token."""
    return {"message": "Logged out successfully", "status": "ok"}


@router.get(
    "/demo-accounts",
    response_model=list[DemoUserItem],
    summary="List Preconfigured Demo Credentials for Rapid Testing",
)
async def get_demo_accounts(db: Session = Depends(get_db)):
    """Returns demo accounts for 1-click login on UI."""
    repo = UserRepository(db)
    repo.seed_default_users()

    return [
        DemoUserItem(
            username="admin",
            email="admin@rag-platform.local",
            role="admin",
            tenant_id="default_tenant",
            sample_password="admin123",
            description="System Administrator with full ingestion & ecosystem rights",
        ),
        DemoUserItem(
            username="demo_user",
            email="analyst@finance.local",
            role="editor",
            tenant_id="finance_dept",
            sample_password="demo123",
            description="Finance Analyst with read/write access to financial datasets",
        ),
        DemoUserItem(
            username="legal_reviewer",
            email="reviewer@legal.local",
            role="viewer",
            tenant_id="legal_ops",
            sample_password="legal123",
            description="Legal Compliance Reviewer with audit & document viewing scope",
        ),
    ]

