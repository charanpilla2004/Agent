"""FastAPI Routes for Agent 9 Sparse Retrieval, Indexing, Lifecycle & Observability."""
from typing import List, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from agents.agent_05_query_intake_validation.app.core.security import AuthenticatedIdentity
from agents.agent_05_query_intake_validation.app.middleware.authentication import (
    get_sync_db,
    require_authenticated_identity,
)
from agents.agent_09_sparse_retrieval.app.api.schemas.index_schema import (
    SparseBulkIndexRequest,
    SparseIndexRequest,
    SparseIndexResponse,
)
from agents.agent_09_sparse_retrieval.app.api.schemas.request_schema import (
    SparseAuthorizationContext,
    SparseRetrievalRequest,
)
from agents.agent_09_sparse_retrieval.app.api.schemas.response_schema import SparseRetrievalResponse
from agents.agent_09_sparse_retrieval.app.core.config import settings
from agents.agent_09_sparse_retrieval.app.core.exceptions import Agent9Error
from agents.agent_09_sparse_retrieval.app.monitoring.metrics import metrics_recorder
from agents.agent_09_sparse_retrieval.app.services.lexical_indexer import LexicalIndexerService
from agents.agent_09_sparse_retrieval.app.services.sparse_search_service import SparseRetrievalService

router = APIRouter(tags=["Agent 09: Sparse Retrieval"])

_SERVICE = SparseRetrievalService()


@router.post("/retrieve", response_model=SparseRetrievalResponse, summary="Execute Lexical BM25 & Exact Identifier Retrieval")
async def retrieve_sparse(
    payload: SparseRetrievalRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    traceparent: Optional[str] = Header(default=None),
) -> SparseRetrievalResponse:
    if identity.role != "super_admin" and (
        payload.tenant_id != identity.tenant_id or payload.user_id != identity.user_id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tenant or user identity mismatch against authenticated token.",
        )

    eff_tenant = identity.tenant_id if identity.role != "super_admin" else payload.tenant_id
    eff_user = identity.user_id if identity.role != "super_admin" else payload.user_id

    verified_scope = SparseAuthorizationContext(
        tenant_id=eff_tenant,
        user_id=eff_user,
        user_roles=(identity.role,),
        group_ids=tuple(identity.group_ids),
        allowed_classifications=("public", "internal")
        if identity.role in {"user", "employee", "viewer", "editor"}
        else ("public", "internal", "confidential", "restricted"),
        enforce_document_acl=True,
    )

    eff_payload = payload.model_copy(
        update={
            "tenant_id": eff_tenant,
            "user_id": eff_user,
            "trace_id": payload.trace_id or traceparent,
        }
    )

    try:
        return _SERVICE.retrieve(db, eff_payload, verified_identity=verified_scope)
    except Agent9Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.post("/index", response_model=SparseIndexResponse, summary="Incrementally Index Document Chunks for BM25 Search")
async def index_document_chunks(
    payload: SparseIndexRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> SparseIndexResponse:
    if identity.role not in {"admin", "super_admin", "editor"}:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient privileges to index documents.")
    if identity.role != "super_admin" and payload.tenant_id != identity.tenant_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-tenant indexing forbidden.")

    try:
        return LexicalIndexerService.index_document(
            db, payload, on_cache_invalidate=_SERVICE.invalidate_tenant_cache
        )
    except Agent9Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.post("/index/bulk", response_model=List[SparseIndexResponse], summary="Bulk Index Multiple Tenant Documents")
async def bulk_index_documents(
    payload: SparseBulkIndexRequest,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> List[SparseIndexResponse]:
    if identity.role not in {"admin", "super_admin", "editor"}:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient privileges to bulk index.")
    if identity.role != "super_admin" and payload.tenant_id != identity.tenant_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-tenant bulk indexing forbidden.")

    try:
        return LexicalIndexerService.bulk_index_documents(
            db, payload, on_cache_invalidate=_SERVICE.invalidate_tenant_cache
        )
    except Agent9Error as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc


@router.delete("/documents/{document_id}", summary="Delete Document from Sparse BM25 Index")
async def delete_sparse_document(
    document_id: str,
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
    tenant_id: Optional[str] = Query(default=None),
) -> dict:
    if identity.role not in {"admin", "super_admin", "editor"}:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient privileges to delete from index.")
    target_tenant = tenant_id if (identity.role == "super_admin" and tenant_id) else identity.tenant_id
    deleted = LexicalIndexerService.delete_document(
        db,
        tenant_id=target_tenant,
        document_id=document_id,
        on_cache_invalidate=_SERVICE.invalidate_tenant_cache,
    )
    return {"status": "deleted", "document_id": document_id, "tenant_id": target_tenant, "deleted_chunks": deleted}


@router.get("/health", summary="Liveness & Backend Health for Agent 9")
async def health_check() -> dict:
    backend_health = _SERVICE.search_backend.health_check()
    return {
        "status": "healthy" if backend_health.get("connected", False) else "degraded",
        "agent": settings.AGENT_NAME,
        "service": settings.SERVICE_NAME,
        "version": settings.AGENT_VERSION,
        "backend": settings.SPARSE_BACKEND,
        "backend_health": backend_health,
        "metrics": metrics_recorder.snapshot(),
    }


@router.get("/index/status", summary="Sparse Index Mapping, Version & Job Status")
async def index_status(
    identity: AuthenticatedIdentity = Depends(require_authenticated_identity),
    db: Session = Depends(get_sync_db),
) -> dict:
    tenant_filter = None if identity.role == "super_admin" else identity.tenant_id
    return LexicalIndexerService.get_index_status(db, tenant_id=tenant_filter)


@router.get("/metrics", summary="Prometheus Metrics for Agent 9")
async def prometheus_metrics() -> Response:
    return Response(
        content=metrics_recorder.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
