"""Integration tests for Agent 8 using isolated ChromaDB, real DB, Upstream Agent 5/6/7 adapters & FastAPI."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_05_query_intake_validation.app.schemas.validated_query import (
    ValidatedQuery,
    ValidatedQueryMetadata,
)
from agents.agent_06_query_intent_routing.interface import Agent06Interface
from agents.agent_07_query_transformation_decomposition.interface import Agent07Interface
from agents.agent_08_dense_retrieval.app.api.routes.health import router as health_router
from agents.agent_08_dense_retrieval.app.api.routes.retrieval import (
    router as retrieval_router,
)
import agents.agent_08_dense_retrieval.app.api.routes.retrieval as retrieval_route_mod
import agents.agent_08_dense_retrieval.app.api.routes.health as health_route_mod
from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseQueryItem,
    DenseRetrievalRequest,
    RetrievalPreferencesSchema,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode, RetrievalStatus
from agents.agent_08_dense_retrieval.app.core.exceptions import CollectionNotFoundError, VectorSearchUnavailableError
from agents.agent_08_dense_retrieval.interface import Agent08Interface
from multi_agent_rag.services.agent_01_document_ingestion.app.core.chat_orchestrator import ChatOrchestrator
import pytest


def test_integration_single_query_parent_child_and_metadata(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    scope = TrustedAuthorizationContext(
        tenant_id="TENANT-A",
        user_id="USER-EMP-1",
        user_roles=("user",),
        allowed_classifications=("public",),
    )
    req = DenseRetrievalRequest(
        request_id="REQ-INT-1",
        tenant_id="TENANT-A",
        user_id="USER-EMP-1",
        queries=[DenseQueryItem(query_id="Q1", text="How many annual leave days do permanent employees get?")],
        knowledge_base_ids=["KB-HR-001"],
        retrieval_preferences=RetrievalPreferencesSchema(
            top_k=5,
            parent_expansion=True,
            representation=RepresentationMode.CHILD_WITH_PARENT,
        ),
    )

    resp = svc.execute(db, req, verified_identity=scope)
    assert resp.status == RetrievalStatus.SUCCESS
    assert resp.statistics.final_candidates >= 1
    assert resp.statistics.parent_chunks_expanded >= 1

    # Child & parent remain distinguishable on the candidate
    top = next(r for r in resp.results if r.parent_chunk_id == "PAR-A1-1")
    assert "22 annual leave days" in top.text or "12 paid sick leave days" in top.text
    assert top.parent_text is not None and "Carry forward limit is 10 days" in top.parent_text
    assert top.source.document_id == "DOC-A1"
    assert top.source.knowledge_base_id == "KB-HR-001"
    assert top.source.classification == "public"


def test_integration_rag_fusion_multiquery_and_missing_parent_warning(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    scope = TrustedAuthorizationContext(
        tenant_id="TENANT-A",
        user_id="USER-EMP-1",
        user_roles=("user",),
        allowed_classifications=("public",),
    )
    req = DenseRetrievalRequest(
        request_id="REQ-INT-FUSION",
        tenant_id="TENANT-A",
        user_id="USER-EMP-1",
        rag_fusion_required=True,
        queries=[
            DenseQueryItem(query_id="Q1", text="maternity leave weeks", type="original", priority=1),
            DenseQueryItem(query_id="Q2", text="annual leave days permanent employee", type="rag_fusion", priority=2),
        ],
        retrieval_preferences=RetrievalPreferencesSchema(top_k=5, parent_expansion=True),
    )
    resp = svc.execute(db, req, verified_identity=scope)
    assert resp.status == RetrievalStatus.SUCCESS
    assert resp.statistics.queries_processed == 2
    assert set(resp.per_query_results.keys()) == {"Q1", "Q2"}

    # CH-A1-ORPHAN must still be returned safely with a missing-parent warning
    orphan = [r for r in resp.results if r.chunk_id == "CH-A1-ORPHAN"]
    assert orphan and any("missing" in w.lower() for w in resp.warnings)


def test_integration_empty_results_missing_collection_and_partial_failure(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]
    scope = TrustedAuthorizationContext(tenant_id="TENANT-A", user_id="USER-1", user_roles=("user",))

    # Empty retrieval via page_number filter outside stored range
    empty_req = DenseRetrievalRequest(
        request_id="REQ-EMPTY",
        tenant_id="TENANT-A",
        user_id="USER-1",
        queries=[DenseQueryItem(query_id="Q1", text="leave policy")],
        metadata_filters={"page_number": {"gte": 999}},
    )
    empty_resp = svc.execute(db, empty_req, verified_identity=scope)
    assert empty_resp.status == RetrievalStatus.NO_RESULTS
    assert empty_resp.results == []

    # Missing collection error
    missing_col_req = DenseRetrievalRequest(
        request_id="REQ-MISSING-COL",
        tenant_id="TENANT-A",
        user_id="USER-1",
        queries=[DenseQueryItem(query_id="Q1", text="leave policy")],
        retrieval_preferences=RetrievalPreferencesSchema(collection_name="non_existent_collection_xyz"),
    )
    with pytest.raises(CollectionNotFoundError):
        svc.execute(db, missing_col_req, verified_identity=scope)

    # Partial failure when one query search persistently raises VectorSearchUnavailableError across retries
    from agents.agent_08_dense_retrieval.tests.conftest import make_deterministic_test_vector
    orig_search = svc.vector_client.search_dense
    bad_vec = make_deterministic_test_vector("password rotation")

    def flaky_search(**kwargs):
        qvec = kwargs.get("query_vector", [])
        if qvec and all(abs(a - b) < 1e-6 for a, b in zip(qvec[:8], bad_vec[:8])):
            raise VectorSearchUnavailableError("Simulated transient vector DB outage")
        return orig_search(**kwargs)

    svc.vector_client.search_dense = flaky_search  # type: ignore[method-assign]
    svc.search_cache.clear()
    try:
        partial_req = DenseRetrievalRequest(
            request_id="REQ-PARTIAL",
            tenant_id="TENANT-A",
            user_id="USER-1",
            rag_fusion_required=True,
            queries=[
                DenseQueryItem(query_id="Q1", text="annual leave", type="original"),
                DenseQueryItem(query_id="Q2", text="password rotation", type="rag_fusion"),
            ],
        )
        partial_resp = svc.execute(db, partial_req, verified_identity=scope)
        assert partial_resp.status == RetrievalStatus.PARTIAL_SUCCESS
        assert partial_resp.statistics.queries_failed >= 1
        assert len(partial_resp.results) >= 1
    finally:
        svc.vector_client.search_dense = orig_search  # type: ignore[method-assign]


def test_integration_upstream_agent5_6_7_8_to_chat_orchestrator_and_api(isolated_env, monkeypatch):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    q_text = "What is our annual leave and sick leave entitlement?"
    validated = ValidatedQuery(
        request_id="REQ-E2E-1",
        trace_id="trace-e2e-1",
        traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        tenant_id="TENANT-A",
        user_id="USER-EMP-1",
        user_role="user",
        conversation_id="CONV-101",
        session_id="SESS-101",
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
        validated_query=validated,
        routing_plan=routing_plan,
        db_session=db,
        embedder=isolated_env["embedding_provider"].get_embedder("BAAI/bge-small-en-v1.5", 384),
    )
    a8_resp = Agent08Interface.retrieve_from_upstream(
        validated_query=validated,
        routing_plan=routing_plan,
        transformation_plan=transformation_plan,
        db_session=db,
        service=svc,
    )
    assert a8_resp.status == RetrievalStatus.SUCCESS
    assert len(a8_resp.results) >= 1

    # Feed into ChatOrchestrator preserving trace + RRF downstream
    orch = ChatOrchestrator()
    chat_out = orch.process_chat(
        message=validated.normalized_query,
        tenant_id="TENANT-A",
        execution_plan=routing_plan,
        transformation_plan=transformation_plan,
        retrieval_plan=a8_resp,
    )
    agent_ids = [t["agent_id"] for t in chat_out["orchestration_trace"]]
    assert "agent_06_query_intent_routing" in agent_ids
    assert "agent_07_query_transformation_decomposition" in agent_ids
    assert "agent_08_dense_retrieval" in agent_ids

    # Test FastAPI endpoints end-to-end
    test_app = FastAPI()
    test_app.include_router(retrieval_router, prefix="/api/v1")
    test_app.include_router(health_router, prefix="/api/v1")

    monkeypatch.setattr(retrieval_route_mod, "_DEFAULT_SERVICE", svc)
    monkeypatch.setattr(health_route_mod, "_vector_client", isolated_env["vector_client"])
    monkeypatch.setattr(health_route_mod, "_emb_provider", isolated_env["embedding_provider"])

    test_app.dependency_overrides[get_sync_db] = lambda: db
    test_app.dependency_overrides[require_authenticated_identity] = lambda: AuthenticatedIdentity(
        user_id="USER-EMP-1",
        username="emp1",
        tenant_id="TENANT-A",
        role="user",
    )

    client = TestClient(test_app)
    r_health = client.get("/api/v1/agents/agent-08/health")
    assert r_health.status_code == 200 and r_health.json()["status"] == "healthy"

    r_ready = client.get("/api/v1/agents/agent-08/ready")
    assert r_ready.status_code == 200 and r_ready.json()["ready"] is True

    r_post = client.post(
        "/api/v1/agents/agent-08/retrieve",
        json={
            "request_id": "REQ-API-1",
            "tenant_id": "TENANT-A",
            "user_id": "USER-EMP-1",
            "queries": [{"query_id": "Q1", "text": "annual leave policy"}],
        },
    )
    assert r_post.status_code == 200
    body = r_post.json()
    assert body["status"] == "SUCCESS"
    assert all(c["source"]["document_id"] != "DOC-B1" for c in body["results"])
