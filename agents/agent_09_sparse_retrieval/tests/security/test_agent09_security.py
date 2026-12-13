"""Mandatory Security & Multi-Tenant Pre-Filtering Tests for Agent 9."""
import pytest
from pydantic import ValidationError

from agents.agent_09_sparse_retrieval.app.api.schemas.request_schema import (
    SparseAuthorizationContext,
    SparseQueryItem,
    SparseRetrievalRequest,
)
from agents.agent_09_sparse_retrieval.app.core.exceptions import SparseAccessDeniedError


def test_security_missing_and_mismatched_tenant_fail_closed(sparse_env):
    db = sparse_env["db"]
    svc = sparse_env["service"]

    with pytest.raises(ValidationError):
        SparseRetrievalRequest(
            request_id="R1", tenant_id="   ", user_id="U1",
            queries=[SparseQueryItem(query_id="Q1", text="Clause 7.2")],
        )

    # Missing verified server authorization fails closed
    no_auth_req = SparseRetrievalRequest(
        request_id="R2", tenant_id="TENANT-A", user_id="U1",
        queries=[SparseQueryItem(query_id="Q1", text="Clause 7.2")],
    )
    with pytest.raises(SparseAccessDeniedError):
        svc.retrieve(db, no_auth_req, verified_identity=None)

    # Attempting to pass cross-tenant ID against Tenant A identity fails
    scope_a = SparseAuthorizationContext(tenant_id="TENANT-A", user_id="U1")
    cross_req = SparseRetrievalRequest(
        request_id="R3", tenant_id="TENANT-B", user_id="U1",
        queries=[SparseQueryItem(query_id="Q1", text="EMP-001")],
    )
    with pytest.raises(SparseAccessDeniedError):
        svc.retrieve(db, cross_req, verified_identity=scope_a)


def test_security_cross_tenant_isolation_and_unauthorized_kb_and_rbac(sparse_env):
    db = sparse_env["db"]
    svc = sparse_env["service"]

    # Regular employee in TENANT-A cannot retrieve TENANT-B or confidential DOC-CONF-1
    emp_scope = SparseAuthorizationContext(
        tenant_id="TENANT-A", user_id="EMP1", user_roles=("user",), allowed_classifications=("public",)
    )
    resp_emp = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-RBAC-1", tenant_id="TENANT-A", user_id="EMP1",
            queries=[SparseQueryItem(query_id="Q1", text="EMP-1024 Clause 7.2 secret salary")],
        ),
        verified_identity=emp_scope,
    )
    chunk_ids = {c.chunk_id for c in resp_emp.results}
    assert "CH-B1" not in chunk_ids
    assert "CH-CONF-1" not in chunk_ids

    # Admin in TENANT-A CAN retrieve DOC-CONF-1, still NEVER TENANT-B CH-B1
    admin_scope = SparseAuthorizationContext(
        tenant_id="TENANT-A", user_id="ADM1", user_roles=("hr_admin",),
        allowed_classifications=("public", "internal", "confidential"),
    )
    resp_adm = svc.retrieve(
        db,
        SparseRetrievalRequest(
            request_id="R-RBAC-2", tenant_id="TENANT-A", user_id="ADM1",
            queries=[SparseQueryItem(query_id="Q1", text="EMP-1024 executive payout Clause 7.2")],
        ),
        verified_identity=admin_scope,
    )
    adm_chunks = {c.chunk_id for c in resp_adm.results}
    assert "CH-CONF-1" in adm_chunks and "CH-B1" not in adm_chunks


def test_security_client_metadata_filter_override_and_cache_isolation(sparse_env):
    db = sparse_env["db"]
    svc = sparse_env["service"]

    emp_scope = SparseAuthorizationContext(
        tenant_id="TENANT-A", user_id="EMP1", user_roles=("user",), allowed_classifications=("public",)
    )
    admin_scope = SparseAuthorizationContext(
        tenant_id="TENANT-A", user_id="ADM1", user_roles=("admin",), allowed_classifications=("public", "confidential")
    )

    # Attempt to sneak tenant_id='TENANT-B' inside metadata_filters raises 403
    with pytest.raises(SparseAccessDeniedError):
        svc.retrieve(
            db,
            SparseRetrievalRequest(
                request_id="R-OVERRIDE", tenant_id="TENANT-A", user_id="EMP1",
                queries=[SparseQueryItem(query_id="Q1", text="Clause 7.2")],
                metadata_filters={"tenant_id": "TENANT-B"},
            ),
            verified_identity=emp_scope,
        )

    # Cache isolation: admin query first -> employee query second must NOT leak CH-CONF-1!
    q = [SparseQueryItem(query_id="Q1", text="EMP-1024 executive payout")]
    r_adm = svc.retrieve(
        db, SparseRetrievalRequest(request_id="RC-1", tenant_id="TENANT-A", user_id="ADM1", queries=q),
        verified_identity=admin_scope,
    )
    assert any(c.chunk_id == "CH-CONF-1" for c in r_adm.results)

    r_emp = svc.retrieve(
        db, SparseRetrievalRequest(request_id="RC-2", tenant_id="TENANT-A", user_id="EMP1", queries=q),
        verified_identity=emp_scope,
    )
    assert all(c.chunk_id != "CH-CONF-1" for c in r_emp.results)
