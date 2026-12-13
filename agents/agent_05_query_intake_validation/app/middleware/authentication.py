"""FastAPI authentication dependency for Agent 05 (fail-closed)."""
from fastapi import Depends, Request
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from agents.agent_05_query_intake_validation.app.core.security import (
    AuthenticatedIdentity,
    verify_user_identity,
)


def get_sync_db():
    """Provides a transactional SQLAlchemy Session."""
    db = SyncSessionLocal()
    try:
        yield db
    finally:
        db.close()


def require_authenticated_identity(
    request: Request,
    db: Session = Depends(get_sync_db),
) -> AuthenticatedIdentity:
    """Enforces verified JWT + active database user resolution prior to request processing."""
    return verify_user_identity(request, db)
