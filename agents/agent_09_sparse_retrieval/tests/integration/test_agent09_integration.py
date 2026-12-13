"""Integration Tests: Exact Clauses/IDs, Phrase/Proximity, Lifecycle, Agents 6/7/8 Fusion & FastAPI Endpoints."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_05_query_intake_validation.app.schemas.validated_query import ValidatedQuery, ValidatedQueryMetadata
from agents.agent_06_query_intent_routing.interface import Agent06Interface
from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface
from agents.agent_09_sparse_retrieval.app.api.routes.sparse_routes import router as sparse_router
import agents.agent_09_sparse_retrieval.app.api.routes.sparse_routes as sparse_routes_mod
from agents.agent_09_sparse_retrieval.app.api.schemas.index_schema import (
    SparseBulkIndexRequest,
    SparseChunkInput,
    SparseIndexRequest,
)
from agents.agent_09_sparse_retrieval.app.api.schemas.request_schema import (
    SparseAuthorizationContext,
    SparseQueryItem,
    SparseRetrievalPreferences,
    SparseRetrievalRequest,
)
from agents.agent_09_sparse_retrieval.app.core.constants import SparseIndexingStatus, SparseRetrievalStatus
from agents.agent_09_sparse_retrieval.app.services.lexical_indexer import LexicalIndexerService
from agents.agent_09_sparse_retrieval.interface import Agent09Interface
from multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator import ChatOrchestrator


def test_integration_exact_clause_7_2_vs_7_20_and_emp_001_vs_emp_1(sparse_env):
    db = sparse_env["db"]
    svc = sparse_env["service"]
    scope = SparseAuthorizationContext(tenant_id="TENANT-A", user_id="U1", user_roles=("user",))

    # Clause 7.2 must strictly outrank 7.20 & never confuse them
    r72 = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-72", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="Clause 7.2 termination notice")],
        ),
        verified_identity=scope,
    )
    assert r72.status == SparseRetrievalStatus.SUCCESS
    assert r72.results[0].chunk_id == "CH-7-2"
    assert r72.results[0].signals.exact_identifier_match is True
    assert r72.results[0].bm25_raw > 0.0
    assert "7.2" in r72.results[0].identifier_matches

    # EMP-001 vs EMP-1 strict boundary
    remp001 = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-EMP001", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="EMP-001")],
            retrieval_preferences=SparseRetrievalPreferences(exact_match_required=True),
        ),
        verified_identity=scope,
    )
    assert [c.chunk_id for c in remp001.results] == ["CH-EMP-001"]

    remp1 = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-EMP1", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="EMP-1")],
            retrieval_preferences=SparseRetrievalPreferences(exact_match_required=True),
        ),
        verified_identity=scope,
    )
    assert [c.chunk_id for c in remp1.results] == ["CH-EMP-1"]


def test_integration_phrase_currency_misspelling_and_no_results(sparse_env):
    db = sparse_env["db"]
    svc = sparse_env["service"]
    scope = SparseAuthorizationContext(tenant_id="TENANT-A", user_id="U1", user_roles=("user",))

    # Exact quoted phrase match
    rphrase = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-PHRASE", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text='"without prior approval"')],
        ),
        verified_identity=scope,
    )
    assert rphrase.results[0].chunk_id == "CH-7-2"
    assert rphrase.results[0].signals.phrase_match is True

    # Currency isolation: INR ₹50,000 ranks INR invoice above USD $50,000 invoice
    rcur = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-INR", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="INV-2026-001 ₹50,000 INR")],
        ),
        verified_identity=scope,
    )
    assert rcur.results[0].chunk_id == "CH-INV-INR"

    # Spelling typo ('terminaton') recovers via fuzzy match
    rfuzzy = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-FUZZY", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="terminaton notice")],
        ),
        verified_identity=scope,
    )
    assert any(c.chunk_id == "CH-7-2" and c.signals.fuzzy_match_used for c in rfuzzy.results)

    # No results returns NO_RESULTS status cleanly (never fabricated docs)
    rnone = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-NONE", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="quantum superconductor policy xyz123")],
        ),
        verified_identity=scope,
    )
    assert rnone.status == SparseRetrievalStatus.NO_RESULTS and rnone.results == []


def test_integration_indexing_idempotency_versioning_partial_bulk_and_delete(sparse_env):
    db = sparse_env["db"]
    svc = sparse_env["service"]
    scope = SparseAuthorizationContext(tenant_id="TENANT-A", user_id="U1", user_roles=("user",))

    req = SparseIndexRequest(
        tenant_id="TENANT-A",
        document_id="DOC-NEW-1",
        document_version=1,
        chunks=[
            SparseChunkInput(
                chunk_id="CH-N1", document_id="DOC-NEW-1", tenant_id="TENANT-A",
                knowledge_base_id="KB-LEGAL-001", title="V1 Policy",
                body="Initial travel stipend v1 clause 9.1.",
            )
        ],
    )
    r1 = LexicalIndexerService.index_document(db, req)
    assert r1.status == SparseIndexingStatus.INDEXED and r1.indexed_chunks == 1

    # Re-indexing same content is idempotent
    r2 = LexicalIndexerService.index_document(db, req)
    assert r2.skipped_idempotent_chunks == 1 and r2.indexed_chunks == 0

    # Atomic version upgrade v1 -> v2 hides v1 cleanly
    LexicalIndexerService.index_document(
        db,
        SparseIndexRequest(
            tenant_id="TENANT-A",
            document_id="DOC-NEW-1",
            document_version=2,
            chunks=[
                SparseChunkInput(
                    chunk_id="CH-N1", document_id="DOC-NEW-1", tenant_id="TENANT-A",
                    knowledge_base_id="KB-LEGAL-001", title="V2 Policy",
                    body="Updated travel stipend v2 clause 9.2.",
                )
            ],
        ),
        on_cache_invalidate=svc.invalidate_tenant_cache,
    )
    search_v2 = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-VER2", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="travel stipend")],
        ),
        verified_identity=scope,
    )
    assert all(c.document_version == 2 for c in search_v2.results if c.document_id == "DOC-NEW-1")

    # Partial bulk indexing mismatch writes DLQ and FAILED status cleanly
    bulk = LexicalIndexerService.bulk_index_documents(
        db,
        SparseBulkIndexRequest(
            tenant_id="TENANT-A",
            documents=[
                SparseIndexRequest(
                    tenant_id="TENANT-A",
                    document_id="DOC-BULK-BAD",
                    chunks=[
                        SparseChunkInput(
                            chunk_id="CH-BAD", document_id="WRONG-DOC", tenant_id="TENANT-A",
                            body="Broken chunk should fail validation into DLQ",
                        )
                    ],
                )
            ],
        ),
    )
    assert bulk[0].status == SparseIndexingStatus.FAILED and bulk[0].failed_chunks == 1

    # Delete removes chunks cleanly from search visibility
    deleted = LexicalIndexerService.delete_document(
        db, tenant_id="TENANT-A", document_id="DOC-NEW-1", on_cache_invalidate=svc.invalidate_tenant_cache
    )
    assert deleted >= 1
    after_del = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-DEL", tenant_id="TENANT-A", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="travel stipend")],
        ),
        verified_identity=scope,
    )
    assert all(c.document_id != "DOC-NEW-1" for c in after_del.results)


def test_integration_agent5_6_7_9_to_chat_orchestrator_and_fastapi(sparse_env, monkeypatch):
    db = sparse_env["db"]
    svc = sparse_env["service"]

    q_text = "What does Clause 7.2 say about termination notice?"
    validated = ValidatedQuery(
        request_id="REQ-SP-E2E",
        trace_id="trace-sp-e2e",
        traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        tenant_id="TENANT-A",
        user_id="USER-1",
        user_role="user",
        conversation_id="CONV-10",
        session_id="SESS-10",
        original_query=q_text,
        normalized_query=q_text,
        language="en",
        language_name="English",
        language_status="SUPPORTED",
        received_at="2026-12-13T08:00:00Z",
        metadata=ValidatedQueryMetadata(
            query_char_length=len(q_text),
            normalized_char_length=len(q_text),
            query_token_count=len(q_text.split()),
        ),
    )

    routing_plan = Agent06Interface.plan_from_validated_query(validated, db_session=db)
    transformation_plan = Agent07Interface.transform_from_upstream(
        validated_query=validated, routing_plan=routing_plan, db_session=db
    )
    a9_resp = Agent09Interface.retrieve_from_upstream(
        validated_query=validated,
        routing_plan=routing_plan,
        transformation_plan=transformation_plan,
        db_session=db,
        service=svc,
    )
    assert a9_resp.status == SparseRetrievalStatus.SUCCESS
    assert a9_resp.results[0].chunk_id == "CH-7-2"

    # Compatible with ChatOrchestrator RRF fusion downstream
    orch = ChatOrchestrator()
    chat_out = orch.process_chat(
        message=q_text,
        tenant_id="TENANT-A",
        execution_plan=routing_plan,
        transformation_plan=transformation_plan,
        sparse_plan=a9_resp,
    )
    agent_ids = [t["agent_id"] for t in chat_out["orchestration_trace"]]
    assert "agent_09_sparse_retrieval" in agent_ids
    assert chat_out["sources"]

    # FastAPI endpoints test
    test_app = FastAPI()
    test_app.include_router(sparse_router, prefix="/api/v1/agents/agent-09")
    monkeypatch.setattr(sparse_routes_mod, "_SERVICE", svc)
    test_app.dependency_overrides[get_sync_db] = lambda: db
    test_app.dependency_overrides[require_authenticated_identity] = lambda: AuthenticatedIdentity(
        user_id="USER-1", username="u1", tenant_id="TENANT-A", role="admin"
    )

    client = TestClient(test_app)
    assert client.get("/api/v1/agents/agent-09/health").json()["status"] == "healthy"
    assert client.get("/api/v1/agents/agent-09/index/status").status_code == 200
    r_ret = client.post(
        "/api/v1/agents/agent-09/retrieve",
        json={
            "request_id": "REQ-HTTP-1",
            "tenant_id": "TENANT-A",
            "user_id": "USER-1",
            "queries": [{"query_id": "Q1", "text": "Clause 7.2"}],
        },
    )
    assert r_ret.status_code == 200 and r_ret.json()["results"][0]["chunk_id"] == "CH-7-2"
