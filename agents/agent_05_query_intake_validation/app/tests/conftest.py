"""Shared pytest fixtures for Agent 05 tests using isolated SQLite database."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.security.auth_service import create_access_token, hash_password
from database.models import Base, ConversationModel, UserModel, UserSessionModel
from agents.agent_05_query_intake_validation.app.api.chat_routes import (
    get_dispatcher,
    get_rate_limiter,
)
from agents.agent_05_query_intake_validation.app.main import create_app
from agents.agent_05_query_intake_validation.app.middleware.authentication import get_sync_db
from agents.agent_05_query_intake_validation.app.services.agent_dispatcher import Agent06Dispatcher
from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
    InMemorySlidingWindowBackend,
    RateLimitService,
)


@pytest.fixture()
def isolated_db(tmp_path):
    db_file = tmp_path / "test_agent05.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    session = SessionLocal()
    try:
        now = datetime.now(timezone.utc)
        users = [
            UserModel(
                id="USER-A1",
                username="alice_a",
                email="alice@alpha.local",
                full_name="Alice Alpha",
                hashed_password=hash_password("pass123"),
                tenant_id="tenant_alpha",
                role="editor",
                is_active=True,
                created_at=now,
            ),
            UserModel(
                id="USER-A2",
                username="bob_a",
                email="bob@alpha.local",
                full_name="Bob Alpha",
                hashed_password=hash_password("pass123"),
                tenant_id="tenant_alpha",
                role="viewer",
                is_active=True,
                created_at=now,
            ),
            UserModel(
                id="USER-B1",
                username="carol_b",
                email="carol@beta.local",
                full_name="Carol Beta",
                hashed_password=hash_password("pass123"),
                tenant_id="tenant_beta",
                role="editor",
                is_active=True,
                created_at=now,
            ),
            UserModel(
                id="USER-INACTIVE",
                username="disabled_u",
                email="disabled@alpha.local",
                full_name="Disabled User",
                hashed_password=hash_password("pass123"),
                tenant_id="tenant_alpha",
                role="editor",
                is_active=False,
                created_at=now,
            ),
        ]
        session.add_all(users)

        convs = [
            ConversationModel(
                id="CONV-A1",
                tenant_id="tenant_alpha",
                user_id="USER-A1",
                title="Alice Leave Policy",
                allowed_roles=[],
                allowed_group_ids=[],
                status="active",
                is_active=True,
                created_at=now,
                updated_at=now,
            ),
            ConversationModel(
                id="CONV-A1-OTHER",
                tenant_id="tenant_alpha",
                user_id="USER-A1",
                title="Alice Secondary Conv",
                allowed_roles=[],
                allowed_group_ids=[],
                status="active",
                is_active=True,
                created_at=now,
                updated_at=now,
            ),
            ConversationModel(
                id="CONV-A1-CLOSED",
                tenant_id="tenant_alpha",
                user_id="USER-A1",
                title="Closed Conv",
                allowed_roles=[],
                allowed_group_ids=[],
                status="closed",
                is_active=False,
                created_at=now,
                updated_at=now,
            ),
            ConversationModel(
                id="CONV-A2",
                tenant_id="tenant_alpha",
                user_id="USER-A2",
                title="Bob Private Conv",
                allowed_roles=[],
                allowed_group_ids=[],
                status="active",
                is_active=True,
                created_at=now,
                updated_at=now,
            ),
            ConversationModel(
                id="CONV-B1",
                tenant_id="tenant_beta",
                user_id="USER-B1",
                title="Carol Beta Conv",
                allowed_roles=[],
                allowed_group_ids=[],
                status="active",
                is_active=True,
                created_at=now,
                updated_at=now,
            ),
        ]
        session.add_all(convs)

        sessions = [
            UserSessionModel(
                id="SESSION-A1",
                tenant_id="tenant_alpha",
                user_id="USER-A1",
                conversation_id="CONV-A1",
                is_active=True,
                is_revoked=False,
                expires_at=now + timedelta(hours=2),
                created_at=now,
                last_seen_at=now,
            ),
            UserSessionModel(
                id="SESSION-A1-EXPIRED",
                tenant_id="tenant_alpha",
                user_id="USER-A1",
                conversation_id="CONV-A1",
                is_active=True,
                is_revoked=False,
                expires_at=now - timedelta(minutes=5),
                created_at=now,
                last_seen_at=now,
            ),
            UserSessionModel(
                id="SESSION-A1-REVOKED",
                tenant_id="tenant_alpha",
                user_id="USER-A1",
                conversation_id="CONV-A1",
                is_active=True,
                is_revoked=True,
                revoked_at=now,
                expires_at=now + timedelta(hours=2),
                created_at=now,
                last_seen_at=now,
            ),
            UserSessionModel(
                id="SESSION-A2",
                tenant_id="tenant_alpha",
                user_id="USER-A2",
                conversation_id="CONV-A2",
                is_active=True,
                is_revoked=False,
                expires_at=now + timedelta(hours=2),
                created_at=now,
                last_seen_at=now,
            ),
            UserSessionModel(
                id="SESSION-B1",
                tenant_id="tenant_beta",
                user_id="USER-B1",
                conversation_id="CONV-B1",
                is_active=True,
                is_revoked=False,
                expires_at=now + timedelta(hours=2),
                created_at=now,
                last_seen_at=now,
            ),
        ]
        session.add_all(sessions)
        session.commit()
        yield session, SessionLocal
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def auth_tokens():
    def _make(user_id: str, tenant_id: str, role: str = "editor", hours: int = 1):
        return create_access_token(
            {"sub": user_id, "tenant_id": tenant_id, "role": role, "username": user_id.lower()},
            expires_delta=timedelta(hours=hours),
        )

    return {
        "alice": _make("USER-A1", "tenant_alpha", "editor", 1),
        "bob": _make("USER-A2", "tenant_alpha", "viewer", 1),
        "carol": _make("USER-B1", "tenant_beta", "editor", 1),
        "expired": _make("USER-A1", "tenant_alpha", "editor", -1),
        "inactive": _make("USER-INACTIVE", "tenant_alpha", "editor", 1),
        "forged_tenant": _make("USER-A1", "tenant_beta", "editor", 1),
    }


@pytest.fixture()
def test_client_bundle(isolated_db):
    _, SessionLocal = isolated_db
    dispatched: list = []

    def _spy_handler(vq):
        dispatched.append(vq)
        return {"accepted": True, "request_id": vq.request_id}

    spy_dispatcher = Agent06Dispatcher(mode="internal", internal_handler=_spy_handler)
    rate_backend = InMemorySlidingWindowBackend()
    limiter = RateLimitService(
        backend=None,
        fallback_backend=rate_backend,
        per_user_limit=20,
        per_tenant_limit=200,
        per_ip_limit=40,
        window_seconds=60,
    )

    app = create_app()

    def override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_sync_db] = override_db
    app.dependency_overrides[get_dispatcher] = lambda: spy_dispatcher
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    with TestClient(app) as client:
        yield client, dispatched, limiter, SessionLocal, app
