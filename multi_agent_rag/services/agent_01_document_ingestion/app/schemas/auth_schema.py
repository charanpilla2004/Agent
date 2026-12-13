"""Pydantic schemas for User Authentication and Token Management."""
from datetime import datetime
from pydantic import BaseModel, Field


class UserSignUpRequest(BaseModel):
    """Payload for registering a new user account bound to a business tenant or platform super_admin."""
    username: str = Field(..., min_length=3, max_length=50, description="Unique username identifier")
    email: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", description="Valid user email address")
    password: str = Field(..., min_length=6, max_length=128, description="Account password")
    full_name: str | None = Field(None, max_length=100, description="Display name of the user")
    account_type: str = Field(default="company_admin", description="'company_admin', 'tenant_user', or 'super_admin'")
    company_name: str | None = Field(None, max_length=120, description="Business/Company name to provision or join")
    tenant_id: str | None = Field(None, max_length=64, description="Tenant organization workspace slug")
    invite_code: str | None = Field(None, max_length=64, description="Invite code required to join an existing company tenant")
    super_admin_key: str | None = Field(None, max_length=128, description="Optional setup key when registering additional super admins")


class UserLoginRequest(BaseModel):
    """Payload for authenticating with username or email and password."""
    username_or_email: str = Field(..., description="Username or email address")
    password: str = Field(..., description="Account plaintext password")


class UserResponse(BaseModel):
    """Public user identity representation."""
    id: str
    username: str
    email: str
    full_name: str | None
    tenant_id: str
    role: str
    is_active: bool
    created_at: datetime
    last_login: datetime | None = None

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    """Authentication token response."""
    access_token: str
    token_type: str = "bearer"
    expires_in_hours: int = 24
    user: UserResponse


class DemoUserItem(BaseModel):
    """Demo account preset for evaluation."""
    username: str
    email: str
    role: str
    tenant_id: str
    sample_password: str
    description: str
