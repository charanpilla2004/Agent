"""User repository providing account persistence and query capabilities."""
from datetime import datetime, timezone
import uuid
from typing import Any, Sequence
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.security.auth_service import (
    hash_password,
    verify_password,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import UserModel


class UserRepository:
    """Manages User account queries, registration, and credential validation."""

    def __init__(self, session: Any):
        # Support both synchronous Session and wrapped AsyncSessionAdapter
        if hasattr(session, "_sync"):
            self.session: Session = session._sync
        elif hasattr(session, "sync_session"):
            self.session: Session = session.sync_session
        else:
            self.session: Session = session

    def get_by_id(self, user_id: str) -> UserModel | None:
        """Finds user by primary key ID."""
        stmt = select(UserModel).where(UserModel.id == user_id)
        return self.session.scalars(stmt).first()

    def get_by_username(self, username: str) -> UserModel | None:
        """Finds user by exact username (case-insensitive)."""
        stmt = select(UserModel).where(UserModel.username.ilike(username.strip()))
        return self.session.scalars(stmt).first()

    def get_by_email(self, email: str) -> UserModel | None:
        """Finds user by exact email (case-insensitive)."""
        stmt = select(UserModel).where(UserModel.email.ilike(email.strip()))
        return self.session.scalars(stmt).first()

    def get_by_username_or_email(self, identifier: str) -> UserModel | None:
        """Finds user by either username or email."""
        clean_id = identifier.strip()
        stmt = select(UserModel).where(
            or_(
                UserModel.username.ilike(clean_id),
                UserModel.email.ilike(clean_id),
            )
        )
        return self.session.scalars(stmt).first()

    def create_user(
        self,
        username: str,
        email: str,
        password: str,
        full_name: str | None = None,
        tenant_id: str = "default_tenant",
        role: str = "editor",
    ) -> UserModel:
        """Creates and stores a new user with hashed credentials."""
        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        hashed_pwd = hash_password(password)

        user = UserModel(
            id=user_id,
            username=username.strip().lower(),
            email=email.strip().lower(),
            full_name=full_name.strip() if full_name else username,
            hashed_password=hashed_pwd,
            tenant_id=tenant_id or "default_tenant",
            role=role or "editor",
            is_active=True,
            created_at=datetime.now(timezone.utc),
        )
        self.session.add(user)
        self.session.commit()
        self.session.refresh(user)
        logger.info("Created new user '%s' (%s) for tenant '%s'", user.username, user.id, user.tenant_id)
        return user

    def authenticate(self, username_or_email: str, plain_password: str) -> UserModel | None:
        """Validates credentials against DB record and updates last_login timestamp."""
        logger.info("UserRepository: querying SQLite 'users' table for identifier '%s'", username_or_email)
        user = self.get_by_username_or_email(username_or_email)
        if not user:
            logger.warning("UserRepository: User '%s' NOT FOUND in SQLite 'users' table", username_or_email)
            return None
        if not user.is_active:
            logger.warning("UserRepository: User '%s' is marked inactive in database", username_or_email)
            return None

        if not verify_password(plain_password, user.hashed_password):
            logger.warning("UserRepository: Password verification failed for user '%s' in database", username_or_email)
            return None

        user.last_login = datetime.now(timezone.utc)
        self.session.commit()
        self.session.refresh(user)
        logger.info("UserRepository: Successfully authenticated '%s' (ID: %s) from SQLite database", user.username, user.id)
        return user

    def seed_default_users(self) -> None:
        """Seeds standard administrative and demo accounts if absent."""
        defaults = [
            {
                "username": "admin",
                "email": "admin@rag-platform.local",
                "password": "admin123",
                "full_name": "System Administrator",
                "tenant_id": "default_tenant",
                "role": "admin",
            },
            {
                "username": "demo_user",
                "email": "analyst@finance.local",
                "password": "demo123",
                "full_name": "Senior Financial Analyst",
                "tenant_id": "finance_dept",
                "role": "editor",
            },
            {
                "username": "legal_reviewer",
                "email": "reviewer@legal.local",
                "password": "legal123",
                "full_name": "Legal Ops Reviewer",
                "tenant_id": "legal_ops",
                "role": "viewer",
            },
        ]

        for item in defaults:
            existing = self.get_by_username(item["username"])
            if not existing:
                try:
                    self.create_user(
                        username=item["username"],
                        email=item["email"],
                        password=item["password"],
                        full_name=item["full_name"],
                        tenant_id=item["tenant_id"],
                        role=item["role"],
                    )
                    logger.info("Seeded default account: %s", item["username"])
                except Exception as e:
                    self.session.rollback()
                    logger.warning("Failed to seed user %s: %s", item["username"], e)
