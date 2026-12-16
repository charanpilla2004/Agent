"""Comprehensive unit, integration, security, and end-to-end tests for persistent conversation memory."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
from typing import List
import chromadb
from chromadb.config import Settings as ChromaSettings
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from agents.agent_05_query_intake_validation.app.middleware.authentication import get_sync_db
from agents.agent_05_query_intake_validation.app.repositories.conversation_repository import (
    ConversationRepository,
)
from backend.api.chat_routes import get_memory_manager
from backend.main import app as gateway_app
from backend.memory.checkpointer import PostgresConversationCheckpointer
from backend.memory.chroma_memory_store import ChromaConversationMemoryStore
from backend.memory.context_builder import ConversationContextBuilder
from backend.memory.memory_service import ConversationMemoryManager
from backend.memory.query_rewriter import ContextualQueryRewriter
from backend.memory.summarizer import ConversationSummarizer
from database.migrations import ensure_memory_schema
from database.models import (
    Base,
    ChatMessageModel,
    ConversationModel,
    ConversationSummaryModel,
    DocumentModel,
    ElementModel,
    LangGraphCheckpointModel,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.dependencies import get_db


class _DeterministicTestEmbedder:
    """Fast, offline 384-dim unit-normalized embedder matching project BGE dimensionality."""

    model_name = "BAAI/bge-small-en-v1.5"
    dimension = 384

    def embed_text(self, text: str, is_query: bool = False) -> List[float]:
        vec = [0.0] * self.dimension
        words = [w.strip(".,?!'\"").lower() for w in (text or "").split() if w.strip(".,?!'\"")]
        if not words:
            vec[0] = 1.0
            return vec
        for w in words:
            h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dimension] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


class _BrokenChromaCollection:
    def upsert(self, *args, **kwargs):
        raise RuntimeError("Simulated ChromaDB upsert outage")

    def query(self, *args, **kwargs):
        raise RuntimeError("Simulated ChromaDB query outage")

    def count(self):
        return 5

    def delete(self, *args, **kwargs):
        raise RuntimeError("Simulated ChromaDB delete outage")


class _BrokenChromaClient:
    def get_or_create_collection(self, *args, **kwargs):
        return _BrokenChromaCollection()


def _setup_isolated_db(tmp_path):
    db_path = tmp_path / "memory_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    ensure_memory_schema(engine)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    return engine, SessionLocal, db_path


def _seed_user_and_conv(db, tenant_id: str, user_id: str, username: str, conv_id: str):
    from database.models import UserModel

    if not db.get(UserModel, user_id):
        db.add(
            UserModel(
                id=user_id,
                username=username,
                email=f"{username}@{tenant_id}.com",
                hashed_password="hashed",
                role="user",
                tenant_id=tenant_id,
                is_active=True,
            )
        )
        db.commit()
    repo = ConversationRepository(db)
    return repo.create_conversation_with_session(
        tenant_id=tenant_id,
        user_id=user_id,
        title=f"Chat for {username}",
        conversation_id=conv_id,
    )


def test_pronoun_and_followup_resolution():
    rewriter = ContextualQueryRewriter(use_llm=False)

    # Example from specification: carry forward annual leave days
    res1 = rewriter.rewrite(
        query="Can I carry them forward?",
        recent_messages=[
            {"role": "user", "content": "What is our leave policy?"},
            {"role": "assistant", "content": "Employees receive 20 annual leave days."},
        ],
    )
    assert res1.was_rewritten is True
    assert "annual leave days" in res1.standalone_query.lower()
    assert "leave policy" in res1.standalone_query.lower()
    assert res1.original_query == "Can I carry them forward?"

    # Pronoun "it" and "that" resolution
    res2 = rewriter.rewrite(
        query="When was it completed?",
        recent_messages=[
            {"role": "user", "content": "Describe the Meeting Intelligence project."},
            {"role": "assistant", "content": "Meeting Intelligence automates meeting transcription."},
        ],
    )
    assert res2.was_rewritten is True
    assert "meeting intelligence" in res2.standalone_query.lower()

    res3 = rewriter.rewrite(
        query="Who approved that?",
        recent_messages=[
            {"role": "user", "content": "Explain the remote work reimbursement policy."},
            {"role": "assistant", "content": "Remote work equipment reimbursement covers up to 500 USD."},
        ],
    )
    assert res3.was_rewritten is True
    assert "remote work reimbursement" in res3.standalone_query.lower()

    # Ambiguous follow-up without prior history requests clarification
    res4 = rewriter.rewrite(query="Can I carry them forward?", recent_messages=[])
    assert res4.clarification_needed is True


def test_memory_persistence_semantic_retrieval_and_isolation(tmp_path):
    _, SessionLocal, _ = _setup_isolated_db(tmp_path)
    chroma_client = chromadb.PersistentClient(
        path=str(tmp_path / "chroma_mem"),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    embedder = _DeterministicTestEmbedder()
    store = ChromaConversationMemoryStore(
        chroma_client=chroma_client,
        collection_name="conversation_memory",
        embedder=embedder,
    )
    manager = ConversationMemoryManager(
        chroma_store=store,
        rewriter=ContextualQueryRewriter(use_llm=False),
        summarizer=ConversationSummarizer(chroma_store=store, trigger_threshold=6, recent_window=2, use_llm=False),
        recent_limit=2,  # Small window to verify older messages are retrieved semantically via ChromaDB
        memory_top_k=3,
        similarity_threshold=0.2,
    )

    with SessionLocal() as db:
        conv_a, sess_a = _seed_user_and_conv(db, "tenant_alpha", "USER-A1", "alice_alpha", "CONV-A1")
        conv_a2, sess_a2 = _seed_user_and_conv(db, "tenant_alpha", "USER-A1", "alice_alpha", "CONV-A2")
        conv_b, sess_b = _seed_user_and_conv(db, "tenant_beta", "USER-B1", "bob_beta", "CONV-B1")

        # Turn 1 (older topic - will fall outside recent_limit=2)
        t1 = manager.persist_turn(
            db=db,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
            conversation_id=conv_a.id,
            session_id=sess_a.id,
            user_query="What is our maternity leave eligibility policy?",
            assistant_response="Full-time employees receive 26 weeks of paid maternity leave.",
            request_id="REQ-1",
        )
        assert t1.chroma_query_stored is True

        # Idempotent retry with same request_id must NOT create duplicate PostgreSQL or ChromaDB records
        t1_retry = manager.persist_turn(
            db=db,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
            conversation_id=conv_a.id,
            session_id=sess_a.id,
            user_query="What is our maternity leave eligibility policy?",
            assistant_response="Full-time employees receive 26 weeks of paid maternity leave.",
            request_id="REQ-1",
        )
        assert t1_retry.user_message_id == t1.user_message_id
        assert t1_retry.assistant_message_id == t1.assistant_message_id

        # Turn 2 & Turn 3 push Turn 1 outside recent_limit=2 (and cross threshold=6 messages to trigger summary!)
        manager.persist_turn(
            db=db,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
            conversation_id=conv_a.id,
            session_id=sess_a.id,
            user_query="How much is the annual travel meal per diem?",
            assistant_response="Travel meal per diem is 60 USD per day.",
            request_id="REQ-2",
        )
        t3 = manager.persist_turn(
            db=db,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
            conversation_id=conv_a.id,
            session_id=sess_a.id,
            user_query="What is the office Wi-Fi guest password rotation cadence?",
            assistant_response="Guest Wi-Fi credentials rotate weekly every Monday.",
            request_id="REQ-3",
        )
        # 6 messages stored -> summarization triggered; original messages preserved!
        assert t3.summarization.triggered is True
        assert t3.summarization.vector_stored is True
        all_msgs = ConversationRepository(db).get_conversation_messages("tenant_alpha", "USER-A1", conv_a.id)
        assert len(all_msgs) == 6

        # Store a message in another tenant (tenant_beta) and another conversation (CONV-A2)
        manager.persist_turn(
            db=db,
            tenant_id="tenant_beta",
            user_id="USER-B1",
            conversation_id=conv_b.id,
            session_id=sess_b.id,
            user_query="Beta Secret Maternity Benefit 999 USD bonus",
            assistant_response="Beta Secret Maternity Benefit is 999 USD.",
            request_id="REQ-B1",
        )
        manager.persist_turn(
            db=db,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
            conversation_id=conv_a2.id,
            session_id=sess_a2.id,
            user_query="Separate conversation about laptop hardware refresh.",
            assistant_response="Laptops refresh every 36 months.",
            request_id="REQ-A2-1",
        )

        # Query semantically related to older Turn 1 ("maternity leave eligibility") in CONV-A1
        prep = manager.prepare_context(
            db=db,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
            conversation_id=conv_a.id,
            query="Remind me about maternity leave eligibility weeks",
            request_id="REQ-4",
        )
        mem_texts = " ".join(
            f"{m['user_query']} {m['assistant_response']}" for m in prep.assembled_context.semantic_memories
        )
        assert "26 weeks" in mem_texts
        assert "Beta Secret" not in mem_texts
        assert "laptop hardware" not in mem_texts.lower()
        assert prep.assembled_context.conversation_summary is not None
        assert prep.checkpoint_id is not None

        # Unrelated query with high similarity threshold excludes irrelevant historical memories
        strict_mgr = ConversationMemoryManager(
            chroma_store=store,
            rewriter=ContextualQueryRewriter(use_llm=False),
            recent_limit=2,
            memory_top_k=3,
            similarity_threshold=0.75,
        )
        prep_irrel = strict_mgr.prepare_context(
            db=db,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
            conversation_id=conv_a.id,
            query="Quantum cryptography satellite trajectory formula",
            request_id="REQ-5",
        )
        assert len([m for m in prep_irrel.assembled_context.semantic_memories if m["memory_type"] == "user_query"]) == 0

        # Ensure only user queries + summaries (never raw assistant answers) exist as vector points in ChromaDB
        col = chroma_client.get_collection("conversation_memory")
        all_chroma = col.get(include=["metadatas"])
        mem_types = {m.get("memory_type") for m in (all_chroma.get("metadatas") or [])}
        assert mem_types.issubset({"user_query", "conversation_summary"})

        # Checkpoints exist per thread_id=CONV-A1
        ckpt = PostgresConversationCheckpointer(db).get_latest_checkpoint(
            thread_id=conv_a.id,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
        )
        assert ckpt is not None and ckpt.thread_id == conv_a.id

        # Deletion removes PostgreSQL rows, summaries, checkpoints, and ChromaDB memories
        assert manager.delete_conversation(
            db=db,
            tenant_id="tenant_alpha",
            user_id="USER-A1",
            conversation_id=conv_a.id,
        )
        assert db.scalars(select(ChatMessageModel).where(ChatMessageModel.conversation_id == conv_a.id)).all() == []
        assert db.scalars(select(ConversationSummaryModel).where(ConversationSummaryModel.conversation_id == conv_a.id)).all() == []
        assert db.scalars(select(LangGraphCheckpointModel).where(LangGraphCheckpointModel.thread_id == conv_a.id)).all() == []
        rem_a = col.get(where={"$and": [{"tenant_id": "tenant_alpha"}, {"conversation_id": conv_a.id}]})
        assert len(rem_a.get("ids") or []) == 0


def test_resumption_after_restart_and_chromadb_failure_resilience(tmp_path):
    engine, SessionLocal, db_path = _setup_isolated_db(tmp_path)
    chroma_dir = tmp_path / "chroma_restart"
    embedder = _DeterministicTestEmbedder()

    # Phase 1: Initial process stores conversation
    client1 = chromadb.PersistentClient(path=str(chroma_dir), settings=ChromaSettings(anonymized_telemetry=False))
    store1 = ChromaConversationMemoryStore(chroma_client=client1, embedder=embedder)
    mgr1 = ConversationMemoryManager(chroma_store=store1, rewriter=ContextualQueryRewriter(use_llm=False))
    with SessionLocal() as db1:
        conv, sess = _seed_user_and_conv(db1, "tenant_r", "USER-R", "robin", "CONV-RESTART")
        mgr1.persist_turn(
            db=db1,
            tenant_id="tenant_r",
            user_id="USER-R",
            conversation_id=conv.id,
            session_id=sess.id,
            user_query="What is our leave policy?",
            assistant_response="Employees receive 20 annual leave days.",
            request_id="REQ-R1",
        )
    engine.dispose()

    # Phase 2: Simulated restart (brand-new SQLAlchemy engine & ChromaDB PersistentClient)
    engine2 = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    SessionLocal2 = sessionmaker(bind=engine2, autocommit=False, autoflush=False)
    client2 = chromadb.PersistentClient(path=str(chroma_dir), settings=ChromaSettings(anonymized_telemetry=False))
    store2 = ChromaConversationMemoryStore(chroma_client=client2, embedder=embedder)
    mgr2 = ConversationMemoryManager(chroma_store=store2, rewriter=ContextualQueryRewriter(use_llm=False))
    with SessionLocal2() as db2:
        prep = mgr2.prepare_context(
            db=db2,
            tenant_id="tenant_r",
            user_id="USER-R",
            conversation_id="CONV-RESTART",
            query="Can I carry them forward?",
            request_id="REQ-R2",
        )
        assert prep.rewrite_result.was_rewritten is True
        assert "annual leave days" in prep.standalone_query.lower()
        assert prep.assembled_context.recent_message_count == 2
    engine2.dispose()

    # Phase 3: ChromaDB outage must NOT corrupt PostgreSQL state
    broken_store = ChromaConversationMemoryStore(chroma_client=_BrokenChromaClient(), embedder=embedder)
    broken_mgr = ConversationMemoryManager(chroma_store=broken_store, rewriter=ContextualQueryRewriter(use_llm=False))
    engine3 = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    SessionLocal3 = sessionmaker(bind=engine3, autocommit=False, autoflush=False)
    with SessionLocal3() as db3:
        prep_ok = broken_mgr.prepare_context(
            db=db3,
            tenant_id="tenant_r",
            user_id="USER-R",
            conversation_id="CONV-RESTART",
            query="Can I carry them forward?",
            request_id="REQ-R3",
        )
        assert prep_ok.assembled_context.recent_message_count == 2
        persisted = broken_mgr.persist_turn(
            db=db3,
            tenant_id="tenant_r",
            user_id="USER-R",
            conversation_id="CONV-RESTART",
            session_id="SESS-MANUAL",
            user_query="Can I carry them forward?",
            assistant_response="Up to 5 unused annual leave days can be carried forward.",
            request_id="REQ-R3",
        )
        assert persisted.chroma_query_stored is False
        assert ConversationRepository(db3).get_message_count("tenant_r", "USER-R", "CONV-RESTART") == 4
    engine3.dispose()


def test_e2e_api_multiturn_memory_and_tenant_security(tmp_path, monkeypatch):
    _, SessionLocal, _ = _setup_isolated_db(tmp_path)
    chroma_client = chromadb.PersistentClient(
        path=str(tmp_path / "chroma_e2e"),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    embedder = _DeterministicTestEmbedder()
    store = ChromaConversationMemoryStore(chroma_client=chroma_client, embedder=embedder)
    mgr = ConversationMemoryManager(chroma_store=store, rewriter=ContextualQueryRewriter(use_llm=False))

    import database.connection as db_conn_mod
    import multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator as chat_orch_mod

    monkeypatch.setattr(chat_orch_mod, "SyncSessionLocal", SessionLocal)
    monkeypatch.setattr(db_conn_mod, "SyncSessionLocal", SessionLocal)

    def override_sync_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    async def override_async_db():
        db = SessionLocal()
        try:
            yield db_conn_mod.AsyncSessionAdapter(db)
        finally:
            db.close()

    gateway_app.dependency_overrides[get_sync_db] = override_sync_db
    gateway_app.dependency_overrides[get_db] = override_async_db
    gateway_app.dependency_overrides[get_memory_manager] = lambda: mgr

    try:
        with TestClient(gateway_app) as client:
            # Signup Company A Admin + Employee, and Company B Admin
            a_admin = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "mem_admin_a",
                    "email": "admin@alpha.io",
                    "password": "Password123",
                    "account_type": "company_admin",
                    "company_name": "Alpha Corp",
                    "tenant_id": "alpha_corp",
                },
            )
            assert a_admin.status_code == 201
            a_admin_token = a_admin.json()["access_token"]
            client.cookies.clear()
            ws_a = client.get("/api/v1/admin/workspace", headers={"Authorization": f"Bearer {a_admin_token}"})
            assert ws_a.status_code == 200
            invite_a = ws_a.json()["invite_code"]

            u1 = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "mem_emp_1",
                    "email": "emp1@alpha.io",
                    "password": "Password123",
                    "account_type": "tenant_user",
                    "tenant_id": "alpha_corp",
                    "invite_code": invite_a,
                },
            )
            assert u1.status_code == 201
            token_u1 = u1.json()["access_token"]
            client.cookies.clear()

            u2 = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "mem_emp_2",
                    "email": "emp2@alpha.io",
                    "password": "Password123",
                    "account_type": "tenant_user",
                    "tenant_id": "alpha_corp",
                    "invite_code": invite_a,
                },
            )
            assert u2.status_code == 201
            token_u2 = u2.json()["access_token"]
            client.cookies.clear()

            b_admin = client.post(
                "/api/v1/auth/signup",
                json={
                    "username": "mem_admin_b",
                    "email": "admin@beta.io",
                    "password": "Password123",
                    "account_type": "company_admin",
                    "company_name": "Beta Corp",
                    "tenant_id": "beta_corp",
                },
            )
            assert b_admin.status_code == 201
            token_b = b_admin.json()["access_token"]
            client.cookies.clear()

            # Seed Alpha Corp leave policy document elements (legacy fallback / RAG compatible)
            with SessionLocal() as sess:
                now = datetime.now(timezone.utc)
                sess.add_all([
                    DocumentModel(
                        id="DOC-ALPHA-LEAVE",
                        tenant_id="alpha_corp",
                        version=1,
                        file_name="alpha_leave_policy.pdf",
                        file_hash="alpha_h1",
                        mime_type="application/pdf",
                        file_size_bytes=512,
                        status="completed",
                        raw_storage_path="raw/alpha_leave_policy.pdf",
                        created_at=now,
                        updated_at=now,
                    ),
                    ElementModel(
                        document_id="DOC-ALPHA-LEAVE",
                        page_number=1,
                        element_id="al1",
                        element_type="paragraph",
                        reading_order_index=0,
                        text=(
                            "Alpha Corp Leave Policy: Full-time employees receive 20 annual leave days per year. "
                            "Employees can carry forward up to 5 unused annual leave days into the next calendar year."
                        ),
                    ),
                ])
                sess.commit()

            # Create conversation using canonical /api/v1/conversations endpoint
            c_resp = client.post(
                "/api/v1/conversations",
                headers={"Authorization": f"Bearer {token_u1}"},
                json={"title": "Leave Policy Chat"},
            )
            assert c_resp.status_code == 201
            conv_id = c_resp.json()["conversation_id"]

            # Query 1 using `query` payload field
            q1 = client.post(
                "/api/v1/chat",
                headers={"Authorization": f"Bearer {token_u1}"},
                json={"conversation_id": conv_id, "query": "What is our leave policy?"},
            )
            assert q1.status_code == 200
            assert q1.json()["conversation_id"] == conv_id
            assert "20 annual leave" in q1.json()["response"] or any(
                "20 annual leave" in s.get("snippet", "") for s in q1.json().get("sources", [])
            )

            # Query 2: Follow-up pronoun "them" without repeating "leave policy" or session_id (tests auto-resume!)
            q2 = client.post(
                "/api/v1/chat",
                headers={"Authorization": f"Bearer {token_u1}"},
                json={"conversation_id": conv_id, "query": "Can I carry them forward?"},
            )
            assert q2.status_code == 200
            q2_data = q2.json()
            assert "annual leave days" in (q2_data.get("standalone_query") or "").lower()
            assert "5 unused annual leave days" in q2_data["response"] or any(
                "carry forward" in s.get("snippet", "").lower() for s in q2_data.get("sources", [])
            )

            # History via /api/v1/conversations/{id}/messages shows all 4 turns
            hist = client.get(
                f"/api/v1/conversations/{conv_id}/messages",
                headers={"Authorization": f"Bearer {token_u1}"},
            )
            assert hist.status_code == 200
            assert len(hist.json()["messages"]) == 4

            # Unauthorized access by same-tenant user 2 & different-tenant user B blocked (403)
            assert client.get(f"/api/v1/conversations/{conv_id}/messages", headers={"Authorization": f"Bearer {token_u2}"}).status_code == 403
            assert client.get(f"/api/v1/conversations/{conv_id}/messages", headers={"Authorization": f"Bearer {token_b}"}).status_code == 403
            assert client.post("/api/v1/chat", headers={"Authorization": f"Bearer {token_u2}"}, json={"conversation_id": conv_id, "query": "hello"}).status_code == 403
            assert client.post("/api/v1/chat", headers={"Authorization": f"Bearer {token_b}"}, json={"conversation_id": conv_id, "query": "hello"}).status_code == 403

            # Delete via /api/v1/conversations/{id} purges DB + ChromaDB + checkpoints
            del_r = client.delete(f"/api/v1/conversations/{conv_id}", headers={"Authorization": f"Bearer {token_u1}"})
            assert del_r.status_code == 200
            assert del_r.json()["status"] == "deleted"
            assert client.get("/api/v1/conversations", headers={"Authorization": f"Bearer {token_u1}"}).json()["conversations"] == []
            col = chroma_client.get_collection("conversation_memory")
            assert len(col.get(where={"conversation_id": conv_id}).get("ids") or []) == 0
    finally:
        gateway_app.dependency_overrides.clear()
