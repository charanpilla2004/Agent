"""Pytest fixtures for Agent 7 tests using isolated SQLite DB & deterministic mocked LLM."""
from datetime import datetime, timezone
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agents.agent_07_query_transformation_decomposition.app.services.llm_service import (
    Agent7LLMService,
)
from database.models import Base, BusinessTenantModel, ChatMessageModel, ConversationModel, UserModel


@pytest.fixture()
def deterministic_llm():
    return Agent7LLMService(enabled=False)


@pytest.fixture()
def agent7_db(tmp_path):
    db_file = tmp_path / "agent7_test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    now = datetime.now(timezone.utc)
    with SessionLocal() as sess:
        sess.add_all([
            BusinessTenantModel(tenant_id="TENANT-A", company_name="Alpha Corp", is_active=True),
            BusinessTenantModel(tenant_id="TENANT-B", company_name="Beta Corp", is_active=True),
            UserModel(id="USER-101", username="alice_a7", email="alice7@alpha.com", hashed_password="x", tenant_id="TENANT-A", role="employee", is_active=True),
            UserModel(id="USER-102", username="bob_a7", email="bob7@alpha.com", hashed_password="x", tenant_id="TENANT-A", role="employee", is_active=True),
            UserModel(id="USER-201", username="eve_a7", email="eve7@beta.com", hashed_password="x", tenant_id="TENANT-B", role="admin", is_active=True),
            ConversationModel(id="CONV-101", tenant_id="TENANT-A", user_id="USER-101", title="HR Leave", is_active=True, status="active", created_at=now, updated_at=now),
            ConversationModel(id="CONV-B-1", tenant_id="TENANT-B", user_id="USER-201", title="Beta Secret", is_active=True, status="active", created_at=now, updated_at=now),
            ChatMessageModel(
                message_id="MSG-1",
                tenant_id="TENANT-A",
                user_id="USER-101",
                conversation_id="CONV-101",
                session_id="S1",
                role="user",
                content="What is our leave policy for permanent employees?",
                created_at=now,
            ),
            ChatMessageModel(
                message_id="MSG-2",
                tenant_id="TENANT-B",
                user_id="USER-201",
                conversation_id="CONV-B-1",
                session_id="S2",
                role="user",
                content="Beta Corp confidential merger details.",
                created_at=now,
            ),
        ])
        sess.commit()

    yield SessionLocal
    engine.dispose()
