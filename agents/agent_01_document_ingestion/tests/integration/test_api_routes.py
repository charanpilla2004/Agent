"""Integration tests for FastAPI application endpoints."""
from fastapi.testclient import TestClient
from multi_agent_rag.services.agent_01_document_ingestion.app.main import app
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.database import (
    Base,
    sync_engine,
)

# Ensure tables exist for tests
Base.metadata.create_all(bind=sync_engine)

client = TestClient(app)


def test_health_check_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "rag_ingestion" in response.text


def test_upload_endpoint():
    sample_content = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"
    files = {"file": ("test_doc.pdf", sample_content, "application/pdf")}
    headers = {"X-Tenant-ID": "test_tenant"}

    response = client.post("/api/v1/upload", files=files, headers=headers)
    assert response.status_code == 202
    data = response.json()
    assert "document_id" in data
    assert "job_id" in data
    assert data["tenant_id"] == "test_tenant"
    assert data["status"] == "received"


def test_ui_and_topology_endpoints():
    response = client.get("/ui")
    assert response.status_code == 200
    assert "Multi-Agent RAG" in response.text

    topo_res = client.get("/api/v1/orchestration/topology")
    assert topo_res.status_code == 200
    topo_data = topo_res.json()
    assert topo_data["ecosystem"] == "Multi-Agent RAG Platform"
    assert len(topo_data["agents"]) in (6, 7)
