"""Mandatory Security & Multi-Tenant Isolation Tests for Agent 8 Dense Retrieval."""
import pytest

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseQueryItem,
    DenseRetrievalRequest,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.core.exceptions import DenseAccessDeniedError
from agents.agent_08_dense_retrieval.app.services.parent_child_resolver import ParentChildResolver
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode


def test_security_tenant_isolation_tenant_a_cannot_read_tenant_b(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    scope_a = TrustedAuthorizationContext(tenant_id="TENANT-A", user_id="USER-A", user_roles=("admin",))
    req = DenseRetrievalRequest(
        request_id="REQ-SEC-1",
        tenant_id="TENANT-A",
        user_id="USER-A",
        queries=[DenseQueryItem(query_id="Q1", text="Tenant B annual leave vacation 30 days")],
    )
    resp = svc.execute(db, req, verified_identity=scope_a)
    doc_ids = {c.source.document_id for c in resp.results}
    assert "DOC-B1" not in doc_ids

    # Attempt to query Tenant B data while authenticated as Tenant A must raise 403
    cross_req = DenseRetrievalRequest(
        request_id="REQ-SEC-CROSS",
        tenant_id="TENANT-B",
        user_id="USER-A",
        queries=[DenseQueryItem(query_id="Q1", text="leave")],
    )
    with pytest.raises(DenseAccessDeniedError):
        svc.execute(db, cross_req, verified_identity=scope_a)


def test_security_rbac_unauthorized_user_blocked_from_confidential_docs(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    user_scope = TrustedAuthorizationContext(
        tenant_id="TENANT-A",
        user_id="REGULAR-EMP",
        user_roles=("user",),
        allowed_classifications=("public",),
    )
    req_user = DenseRetrievalRequest(
        request_id="REQ-SEC-RBAC-USER",
        tenant_id="TENANT-A",
        user_id="REGULAR-EMP",
        queries=[DenseQueryItem(query_id="Q1", text="Executive salary bonus confidential compensation")],
    )
    resp_user = svc.execute(db, req_user, verified_identity=user_scope)
    assert all(c.source.document_id != "DOC-A2" for c in resp_user.results)

    # Admin user MUST be able to retrieve DOC-A2
    admin_scope = TrustedAuthorizationContext(
        tenant_id="TENANT-A",
        user_id="HR-ADMIN",
        user_roles=("hr_admin",),
        allowed_classifications=("public", "internal", "confidential"),
    )
    req_admin = DenseRetrievalRequest(
        request_id="REQ-SEC-RBAC-ADMIN",
        tenant_id="TENANT-A",
        user_id="HR-ADMIN",
        queries=[DenseQueryItem(query_id="Q1", text="Executive salary bonus confidential compensation")],
    )
    resp_admin = svc.execute(db, req_admin, verified_identity=admin_scope)
    assert any(c.source.document_id == "DOC-A2" for c in resp_admin.results)


def test_security_missing_verification_context_fails_closed(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    req = DenseRetrievalRequest(
        request_id="REQ-SEC-NOAUTH",
        tenant_id="TENANT-A",
        user_id="USER-A",
        queries=[DenseQueryItem(query_id="Q1", text="leave")],
        authorized_scope=None,
    )
    with pytest.raises(DenseAccessDeniedError):
        svc.execute(db, req, verified_identity=None)


def test_security_parent_expansion_blocks_unauthorized_parent(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    # Retrieve normal public child, tamper parent_chunk_id to point to confidential PAR-A2-SECRET
    scope_user = TrustedAuthorizationContext(
        tenant_id="TENANT-A",
        user_id="REGULAR-EMP",
        user_roles=("user",),
    )
    req = DenseRetrievalRequest(
        request_id="REQ-SEC-PAR",
        tenant_id="TENANT-A",
        user_id="REGULAR-EMP",
        queries=[DenseQueryItem(query_id="Q1", text="annual leave days")],
    )
    resp = svc.execute(db, req, verified_identity=scope_user)
    tampered_cand = resp.results[0].model_copy(update={"parent_chunk_id": "PAR-A2-SECRET", "parent_text": None})

    resolved, expanded_cnt, warnings = ParentChildResolver.resolve(
        db,
        scope=scope_user,
        candidates=[tampered_cand],
        representation=RepresentationMode.CHILD_WITH_PARENT,
        parent_expansion_enabled=True,
    )
    assert expanded_cnt == 0
    assert resolved[0].parent_text is None
    assert any("denied" in w.lower() for w in warnings)


def test_security_deleted_and_inactive_versions_never_returned(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    scope = TrustedAuthorizationContext(tenant_id="TENANT-A", user_id="ADMIN", user_roles=("admin",))
    # Query specifically matching deleted DOC-A4 text
    req_del = DenseRetrievalRequest(
        request_id="REQ-SEC-DEL",
        tenant_id="TENANT-A",
        user_id="ADMIN",
        queries=[DenseQueryItem(query_id="Q1", text="travel expense reimbursement allowance invoice")],
    )
    resp_del = svc.execute(db, req_del, verified_identity=scope)
    assert all(c.source.document_id != "DOC-A4" for c in resp_del.results)

    # Query password rotation -> must NEVER return CH-A3-V1 (is_active=False)
    req_ver = DenseRetrievalRequest(
        request_id="REQ-SEC-VER",
        tenant_id="TENANT-A",
        user_id="ADMIN",
        queries=[DenseQueryItem(query_id="Q1", text="Old password rotation 180 days deprecated")],
    )
    resp_ver = svc.execute(db, req_ver, verified_identity=scope)
    assert all(c.chunk_id != "CH-A3-V1" for c in resp_ver.results)


def test_security_frontend_filters_cannot_override_tenant_and_cache_isolated(isolated_env):
    db = isolated_env["db"]
    svc = isolated_env["service"]

    user_scope = TrustedAuthorizationContext(tenant_id="TENANT-A", user_id="EMP1", user_roles=("user",))
    admin_scope = TrustedAuthorizationContext(tenant_id="TENANT-A", user_id="ADMIN1", user_roles=("admin",))

    # Attempting to sneak tenant_id='TENANT-B' inside metadata_filters must raise 403
    evil_req = DenseRetrievalRequest(
        request_id="REQ-EVIL-FILTER",
        tenant_id="TENANT-A",
        user_id="EMP1",
        queries=[DenseQueryItem(query_id="Q1", text="leave")],
        metadata_filters={"tenant_id": "TENANT-B"},
    )
    with pytest.raises(DenseAccessDeniedError):
        svc.execute(db, evil_req, verified_identity=user_scope)

    # Cache isolation check: admin executes first -> confidential doc cached under admin's user/roles key;
    # regular user executing exact same query must NOT receive admin's cached confidential hit!
    admin_q = DenseRetrievalRequest(
        request_id="REQ-CACHE-A",
        tenant_id="TENANT-A",
        user_id="ADMIN1",
        queries=[DenseQueryItem(query_id="Q1", text="Executive salary bonus confidential compensation")],
    )
    admin_res = svc.execute(db, admin_q, verified_identity=admin_scope)
    assert any(c.source.document_id == "DOC-A2" for c in admin_res.results)

    user_q = DenseRetrievalRequest(
        request_id="REQ-CACHE-U",
        tenant_id="TENANT-A",
        user_id="EMP1",
        queries=[DenseQueryItem(query_id="Q1", text="Executive salary bonus confidential compensation")],
    )
    user_res = svc.execute(db, user_q, verified_identity=user_scope)
    assert all(c.source.document_id != "DOC-A2" for c in user_res.results)
