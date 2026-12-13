"""In-Process Integration Facade Connecting Agents 4/5/6/7 and ChatOrchestrator to Agent 9 Sparse Retrieval."""
from typing import Any, List, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from agents.agent_09_sparse_retrieval.app.api.schemas.index_schema import SparseIndexRequest
from agents.agent_09_sparse_retrieval.app.api.schemas.request_schema import (
    SparseAuthorizationContext,
    SparseQueryItem,
    SparseRetrievalPreferences,
    SparseRetrievalRequest,
)
from agents.agent_09_sparse_retrieval.app.api.schemas.response_schema import SparseRetrievalResponse
from agents.agent_09_sparse_retrieval.app.core.config import settings
from agents.agent_09_sparse_retrieval.app.services.lexical_indexer import LexicalIndexerService
from agents.agent_09_sparse_retrieval.app.services.sparse_search_service import SparseRetrievalService


class Agent09Interface:
    """In-process adapter translating upstream Agent 5/6/7 contracts into Agent 9 calls."""

    _default_service: Optional[SparseRetrievalService] = None

    @classmethod
    def get_service(cls) -> SparseRetrievalService:
        if cls._default_service is None:
            cls._default_service = SparseRetrievalService()
        return cls._default_service

    @classmethod
    def retrieve_from_upstream(
        cls,
        *,
        validated_query: Any,
        routing_plan: Optional[Any] = None,
        transformation_plan: Optional[Any] = None,
        db_session: Optional[Session] = None,
        top_k: int = settings.DEFAULT_TOP_K,
        document_filters: Optional[List[str]] = None,
        exact_match_required: bool = False,
        service: Optional[SparseRetrievalService] = None,
    ) -> SparseRetrievalResponse:
        own_session = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            tenant_id = str(getattr(validated_query, "tenant_id"))
            user_id = str(getattr(validated_query, "user_id"))
            conv_id = str(getattr(validated_query, "conversation_id", "DEFAULT") or "DEFAULT")
            req_id = str(getattr(validated_query, "request_id"))
            trace_id = getattr(validated_query, "trace_id", None)
            orig_q = str(getattr(validated_query, "normalized_query", None) or getattr(validated_query, "original_query", ""))

            raw_roles = getattr(validated_query, "user_roles", None)
            if not raw_roles:
                sr = getattr(validated_query, "user_role", None)
                raw_roles = [sr] if sr else ["user"]
            user_roles = tuple(str(r) for r in raw_roles if r)

            raw_groups = getattr(validated_query, "group_ids", None)
            if not raw_groups and getattr(validated_query, "metadata", None) is not None:
                raw_groups = (validated_query.metadata.document_access_scope or {}).get("group_ids", [])
            group_ids = tuple(str(g) for g in (raw_groups or []))

            # Honor Agent 6 sparse routing directives
            sparse_required = True
            kb_ids: List[str] = []
            auth_docs = list(document_filters or [])
            decomp_req = False
            fusion_req = False
            domain_hint: Optional[str] = None

            if routing_plan is not None:
                exec_plan = getattr(routing_plan, "execution_plan", None)
                qp = getattr(routing_plan, "query_processing", None)
                cls_sum = getattr(routing_plan, "classification", None)
                if cls_sum is not None:
                    domain_hint = getattr(cls_sum, "domain", None)
                if exec_plan is not None:
                    kb_ids = list(getattr(exec_plan, "knowledge_base_ids", []) or [])
                    if not auth_docs:
                        auth_docs = list(getattr(exec_plan, "document_ids", []) or [])
                    caps = [str(c).lower() for c in (getattr(exec_plan, "retrieval_capabilities", None) or [])]
                    if caps:
                        sparse_required = any("sparse" in c or "bm25" in c or "hybrid" in c for c in caps)
                if qp is not None:
                    decomp_req = bool(getattr(qp, "decomposition_required", False))
                    fusion_req = bool(getattr(qp, "rag_fusion_required", False))
                    strat = str(getattr(getattr(qp, "retrieval_strategy", None), "value", "") or "").upper()
                    if strat == "NO_DOCUMENT_RETRIEVAL":
                        sparse_required = False

            # Honor Agent 7 transformed queries & sparse keyword variants
            sparse_queries: List[SparseQueryItem] = []
            if transformation_plan is not None:
                a7_queries = list(getattr(transformation_plan, "queries", []) or [])
                for qrec in a7_queries:
                    if not getattr(qrec, "retrieval_enabled", True):
                        continue
                    qt_val = getattr(getattr(qrec, "query_type", None), "value", None) or str(getattr(qrec, "query_type", "original"))
                    if qt_val.lower() == "hyde":
                        continue
                    method_val = getattr(getattr(qrec, "transformation_method", None), "value", None) or str(
                        getattr(qrec, "transformation_method", "original")
                    )
                    mlow = method_val.lower()
                    mapped_type = "rag_fusion" if mlow in {"multi_query", "rag_fusion"} else (
                        "decomposed" if mlow in {"decomposition", "multi_hop"} else mlow
                    )
                    if mapped_type == "decomposed":
                        decomp_req = True
                    if mapped_type == "rag_fusion":
                        fusion_req = True
                    sparse_queries.append(
                        SparseQueryItem(
                            query_id=str(qrec.query_id),
                            parent_query_id=str(getattr(qrec, "parent_query_id", "") or "") or None,
                            original_query_id=str(getattr(qrec, "original_query_id", "") or "") or None,
                            text=str(qrec.query_text),
                            type=mapped_type,
                            priority=int(getattr(qrec, "priority", 1) or 1),
                        )
                    )

            if not sparse_queries:
                sparse_queries.append(
                    SparseQueryItem(
                        query_id="SQ-ORIG-01",
                        original_query_id="SQ-ORIG-01",
                        text=orig_q,
                        type="original",
                        priority=1,
                    )
                )

            verified_scope = SparseAuthorizationContext(
                tenant_id=tenant_id,
                user_id=user_id,
                user_roles=user_roles,
                group_ids=group_ids,
                allowed_classifications=("public", "internal")
                if all(r.lower() in {"user", "employee", "viewer", "editor"} for r in user_roles)
                else ("public", "internal", "confidential", "restricted"),
                enforce_document_acl=True,
            )

            req = SparseRetrievalRequest(
                request_id=req_id,
                trace_id=trace_id,
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conv_id,
                original_query=orig_q,
                queries=sparse_queries[: settings.MAX_QUERIES_PER_REQUEST],
                knowledge_base_ids=kb_ids,
                document_filters=auth_docs,
                sparse_required=sparse_required,
                decomposition_required=decomp_req,
                rag_fusion_required=fusion_req,
                retrieval_preferences=SparseRetrievalPreferences(
                    top_k=top_k,
                    exact_match_required=exact_match_required,
                    domain_hint=domain_hint,
                ),
                authorization_context=verified_scope,
            )
            svc = service or cls.get_service()
            return svc.retrieve(db, req, verified_identity=verified_scope)
        finally:
            if own_session:
                db.close()

    @classmethod
    def delete_document(
        cls,
        *,
        tenant_id: str,
        document_id: str,
        db_session: Optional[Session] = None,
    ) -> int:
        own = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            svc = cls.get_service()
            return LexicalIndexerService.delete_document(
                db,
                tenant_id=tenant_id,
                document_id=document_id,
                on_cache_invalidate=svc.invalidate_tenant_cache,
            )
        finally:
            if own:
                db.close()
