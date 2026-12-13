"""Role-based Administration APIs for Company Admins (tenant-scoped) and Super Admins (platform-wide)."""
import secrets
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from database.models import (
    BusinessTenantModel,
    ConversationModel,
    DocumentModel,
    JobModel,
    UserModel,
    VectorPointModel,
)
from database.repositories.user_repository import UserRepository

router = APIRouter(tags=["Admin & Super Admin Management"])


class AdminCreateUserRequest(BaseModel):
    """Company Admin request to provision a connected user inside their own company tenant."""
    username: str = Field(..., min_length=3, max_length=50)
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(..., min_length=6, max_length=128)
    full_name: Optional[str] = Field(default=None, max_length=100)


class ToggleUserStatusRequest(BaseModel):
    is_active: bool


def _require_admin_or_super_admin(identity: AuthenticatedIdentity) -> None:
    if identity.role not in {"admin", "super_admin"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Company Admin or Super Admin privileges required.",
        )


def _require_super_admin(identity: AuthenticatedIdentity) -> None:
    if identity.role != "super_admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Platform Super Admin privileges required.",
        )


@router.get("/admin/workspace", summary="Get Company Admin Workspace, Invite Code, Users & Stats")
async def get_admin_workspace(
    tenant_id: Optional[str] = None,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
):
    """Returns tenant details, invite code, connected users, and document/vector stats.
    Company Admins are strictly scoped to their own tenant; Super Admins may inspect any tenant.
    """
    _require_admin_or_super_admin(identity)
    target_tenant = tenant_id if (identity.role == "super_admin" and tenant_id) else identity.tenant_id

    if identity.role != "super_admin" and tenant_id and tenant_id != identity.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-tenant workspace inspection is forbidden.",
        )

    tenant_row = db.scalars(
        select(BusinessTenantModel).where(BusinessTenantModel.tenant_id == target_tenant)
    ).first()
    users = db.scalars(
        select(UserModel).where(UserModel.tenant_id == target_tenant).order_by(UserModel.created_at.desc())
    ).all()
    doc_count = db.scalar(
        select(func.count()).select_from(DocumentModel).where(DocumentModel.tenant_id == target_tenant)
    ) or 0
    vec_count = db.scalar(
        select(func.count()).select_from(VectorPointModel).where(
            VectorPointModel.tenant_id == target_tenant,
            VectorPointModel.is_active.is_(True),
        )
    ) or 0
    conv_count = db.scalar(
        select(func.count()).select_from(ConversationModel).where(ConversationModel.tenant_id == target_tenant)
    ) or 0

    return {
        "tenant_id": target_tenant,
        "company_name": tenant_row.company_name if tenant_row else target_tenant,
        "invite_code": tenant_row.invite_code if tenant_row else None,
        "is_active": tenant_row.is_active if tenant_row else True,
        "stats": {
            "total_users": len(users),
            "total_documents": int(doc_count),
            "active_vectors": int(vec_count),
            "total_conversations": int(conv_count),
        },
        "users": [
            {
                "id": u.id,
                "username": u.username,
                "email": u.email,
                "full_name": u.full_name,
                "role": u.role,
                "is_active": u.is_active,
                "created_at": u.created_at.isoformat() if u.created_at else None,
                "last_login": u.last_login.isoformat() if u.last_login else None,
            }
            for u in users
        ],
    }


@router.post("/admin/users", status_code=status.HTTP_201_CREATED, summary="Create Connected Company User")
async def admin_create_company_user(
    payload: AdminCreateUserRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
):
    """Allows a Company Admin to create a 'user' account strictly inside their own company tenant."""
    _require_admin_or_super_admin(identity)
    repo = UserRepository(db)
    if repo.get_by_username(payload.username):
        raise HTTPException(status_code=409, detail=f"Username '{payload.username}' is already taken.")
    if repo.get_by_email(payload.email):
        raise HTTPException(status_code=409, detail=f"Email '{payload.email}' is already registered.")

    user = repo.create_user(
        username=payload.username,
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name,
        tenant_id=identity.tenant_id,
        role="user",
    )
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name,
        "tenant_id": user.tenant_id,
        "role": user.role,
        "is_active": user.is_active,
    }


@router.patch("/admin/users/{user_id}/status", summary="Activate or Deactivate Company User")
async def admin_toggle_user_status(
    user_id: str,
    payload: ToggleUserStatusRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
):
    """Updates is_active for a user within the Admin's own company (or any company for Super Admin)."""
    _require_admin_or_super_admin(identity)
    user = db.scalars(select(UserModel).where(UserModel.id == user_id)).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    if identity.role != "super_admin" and str(user.tenant_id) != identity.tenant_id:
        raise HTTPException(status_code=403, detail="Cannot manage users outside your business tenant.")
    if str(user.id) == identity.user_id and not payload.is_active:
        raise HTTPException(status_code=400, detail="You cannot deactivate your own active account.")

    user.is_active = payload.is_active
    db.commit()
    return {"id": user.id, "username": user.username, "is_active": user.is_active}


@router.post("/admin/workspace/rotate-invite", summary="Rotate Company Invite Code")
async def rotate_company_invite_code(
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
):
    """Generates a new company invite code for joining employees."""
    _require_admin_or_super_admin(identity)
    tenant_row = db.scalars(
        select(BusinessTenantModel).where(BusinessTenantModel.tenant_id == identity.tenant_id)
    ).first()
    if not tenant_row:
        raise HTTPException(status_code=404, detail="Company workspace record not found.")

    new_code = f"{identity.tenant_id.upper()[:8]}-{secrets.token_hex(3).upper()}"
    tenant_row.invite_code = new_code
    db.commit()
    return {"tenant_id": tenant_row.tenant_id, "invite_code": new_code}


@router.get("/superadmin/overview", summary="Super Admin Global Multi-Tenant Overview")
async def get_superadmin_overview(
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
):
    """Returns all registered business tenants, users, documents, vectors, and jobs across the platform."""
    _require_super_admin(identity)

    tenants = db.scalars(
        select(BusinessTenantModel).order_by(BusinessTenantModel.created_at.desc())
    ).all()
    all_users = db.scalars(select(UserModel).order_by(UserModel.created_at.desc())).all()
    all_docs = db.scalars(select(DocumentModel).order_by(DocumentModel.created_at.desc())).all()
    recent_jobs = db.scalars(select(JobModel).order_by(JobModel.created_at.desc()).limit(25)).all()

    tenant_summaries = []
    for t in tenants:
        t_users = [u for u in all_users if u.tenant_id == t.tenant_id]
        t_docs = [d for d in all_docs if d.tenant_id == t.tenant_id]
        t_vecs = db.scalar(
            select(func.count()).select_from(VectorPointModel).where(
                VectorPointModel.tenant_id == t.tenant_id,
                VectorPointModel.is_active.is_(True),
            )
        ) or 0
        t_convs = db.scalar(
            select(func.count()).select_from(ConversationModel).where(ConversationModel.tenant_id == t.tenant_id)
        ) or 0
        tenant_summaries.append({
            "tenant_id": t.tenant_id,
            "company_name": t.company_name,
            "invite_code": t.invite_code,
            "is_active": t.is_active,
            "created_at": t.created_at.isoformat() if t.created_at else None,
            "users_count": len(t_users),
            "documents_count": len(t_docs),
            "active_vectors": int(t_vecs),
            "conversations_count": int(t_convs),
        })

    return {
        "platform_stats": {
            "total_tenants": len(tenants),
            "total_users": len(all_users),
            "total_documents": len(all_docs),
            "total_recent_jobs": len(recent_jobs),
        },
        "tenants": tenant_summaries,
        "users": [
            {
                "id": u.id,
                "username": u.username,
                "email": u.email,
                "full_name": u.full_name,
                "tenant_id": u.tenant_id,
                "role": u.role,
                "is_active": u.is_active,
                "created_at": u.created_at.isoformat() if u.created_at else None,
            }
            for u in all_users
        ],
        "recent_jobs": [
            {
                "job_id": j.id,
                "document_id": j.document_id,
                "tenant_id": j.tenant_id,
                "status": j.status,
                "stage": j.stage,
                "progress_percentage": j.progress_percentage,
                "created_at": j.created_at.isoformat() if j.created_at else None,
            }
            for j in recent_jobs
        ],
    }
