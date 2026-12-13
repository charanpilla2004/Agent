"""Security & Tenant Isolation Tests for Agent 10 Hybrid Retrieval & Fusion."""
from datetime import datetime, timedelta, timezone
import pytest

from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import (
    FusionTenantSecurityError,
    FusionValidationError,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.query_context import (
    FusionExecutionContext,
    RetrieverExecutionEnvelope,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import (
    RawRetrievalCandidate,
    RetrieverType,
)
from agents.agent_10_hybrid_retrieval_fusion.app.services.fusion_orchestrator import HybridFusionService


def _c(cid: str, tenant: str, kb: str = "KB-A", doc: str = "DOC-A", ret: RetrieverType = RetrieverType.DENSE) -> RawRetrievalCandidate:
    return RawRetrievalCandidate(
        chunk_id=cid, document_id=doc, tenant_id=tenant, knowledge_base_id=kb,
        query_id="Q1", retriever=ret, original_rank=1, original_score=0.9,
        retrieval_execution_id=f"E_{ret.value}_{cid}", text=f"text {cid}",
    )


def test_security_cross_tenant_injection_and_identity_mismatch_blocked():
    svc = HybridFusionService()
    # Cross-tenant candidate injected inside dense_results
    cross_cand_req = HybridFusionRequest(
        request_id="REQ-S1",
        tenant_id="TENANT-A",
        original_query="leave policy",
        dense_results=[_c("CH-EVIL", "TENANT-B")],
        sparse_results=[_c("CH-GOOD", "TENANT-A", ret=RetrieverType.SPARSE)],
    )
    with pytest.raises(FusionTenantSecurityError):
        svc.fuse(cross_cand_req, verified_tenant_id="TENANT-A", use_cache=False)

    # Request tenant mismatches authenticated JWT tenant
    with pytest.raises(FusionTenantSecurityError):
        svc.fuse(
            HybridFusionRequest(request_id="REQ-S2", tenant_id="TENANT-B", original_query="x"),
            verified_tenant_id="TENANT-A",
            use_cache=False,
        )

    # Disabling tenant isolation via execution context is forbidden
    with pytest.raises(FusionTenantSecurityError):
        svc.fuse(
            HybridFusionRequest(
                request_id="REQ-S3",
                tenant_id="TENANT-A",
                original_query="x",
                execution_context=FusionExecutionContext(enforce_tenant_isolation=False),
            ),
            verified_tenant_id="TENANT-A",
            use_cache=False,
        )


def test_security_unauthorized_kb_stale_execution_and_cache_isolation():
    svc = HybridFusionService()
    # Unauthorized KB chunk rejected cleanly
    kb_req = HybridFusionRequest(
        request_id="REQ-KB",
        tenant_id="TENANT-A",
        knowledge_base_ids=["KB-PUBLIC"],
        original_query="budget",
        dense_results=[
            _c("CH-OK", "TENANT-A", kb="KB-PUBLIC"),
            _c("CH-SECRET-KB", "TENANT-A", kb="KB-EXEC-PRIVATE", doc="DOC-SEC"),
        ],
        execution_context=FusionExecutionContext(authorized_knowledge_base_ids=("KB-PUBLIC",)),
    )
    kb_resp = svc.fuse(kb_req, verified_tenant_id="TENANT-A", use_cache=False)
    assert [c.chunk_id for c in kb_resp.candidates] == ["CH-OK"]

    # Stale timestamp rejected
    stale_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    stale_req = HybridFusionRequest(
        request_id="REQ-STALE",
        tenant_id="TENANT-A",
        original_query="budget",
        dense_execution=RetrieverExecutionEnvelope(retriever="dense", execution_id="D1", timestamp_utc=stale_ts),
    )
    with pytest.raises(FusionValidationError):
        svc.fuse(stale_req, verified_tenant_id="TENANT-A", use_cache=False)

    # Cache isolation across different users/roles in same tenant or across tenants
    svc.cache.clear()
    base = HybridFusionRequest(
        request_id="REQ-CACHE-1",
        tenant_id="TENANT-A",
        original_query="policy",
        dense_results=[_c("CH-C1", "TENANT-A")],
        execution_context=FusionExecutionContext(user_id="USER-1", user_roles=("user",)),
    )
    r1 = svc.fuse(base, verified_tenant_id="TENANT-A", use_cache=True)
    # Different tenant or user with different results must NOT hit wrong tenant cache
    other = HybridFusionRequest(
        request_id="REQ-CACHE-2",
        tenant_id="TENANT-B",
        original_query="policy",
        dense_results=[_c("CH-B1", "TENANT-B")],
        execution_context=FusionExecutionContext(user_id="USER-2", user_roles=("user",)),
    )
    r2 = svc.fuse(other, verified_tenant_id="TENANT-B", use_cache=True)
    assert r1.candidates[0].tenant_id == "TENANT-A" and r2.candidates[0].tenant_id == "TENANT-B"
