"""In-Process Integration Facade Connecting Agents 5/6/7 to Agent 8 Dense Retrieval."""
from typing import Any, List, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseQueryItem,
    DenseRetrievalRequest,
    RetrievalPreferencesSchema,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import DenseRetrievalResponse
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode
from agents.agent_08_dense_retrieval.app.services.dense_search_service import DenseRetrievalService


def _map_method_to_query_type(method_val: str) -> str:
    low = (method_val or "").strip().lower()
    mapping = {
        "original": "original",
        "rewrite": "rewritten",
        "expansion": "expanded",
        "multi_query": "rag_fusion",
        "rag_fusion": "rag_fusion",
        "decomposition": "decomposed",
        "multi_hop": "decomposed",
        "hyde": "hyde",
        "followup_resolution": "rewritten",
    }
    return mapping.get(low, "original")


class Agent08Interface:
    """In-process adapter translating Agent 5/6/7 contracts into Agent 8 Dense Retrieval calls."""

    _default_service: Optional[DenseRetrievalService] = None

    @classmethod
    def get_service(cls) -> DenseRetrievalService:
        if cls._default_service is None:
            cls._default_service = DenseRetrievalService()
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
        parent_expansion: bool = settings.PARENT_EXPANSION_ENABLED,
        document_filters: Optional[List[str]] = None,
        collection_name: Optional[str] = None,
        service: Optional[DenseRetrievalService] = None,
    ) -> DenseRetrievalResponse:
        """Executes dense retrieval directly from Agent 5/6/7 in-process outputs."""
        own_session = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            tenant_id = str(getattr(validated_query, "tenant_id"))
            user_id = str(getattr(validated_query, "user_id"))
            conv_id = str(getattr(validated_query, "conversation_id", "DEFAULT") or "DEFAULT")
            req_id = str(getattr(validated_query, "request_id"))
            trace_id = getattr(validated_query, "trace_id", None)
            resolved_tp_q = (
                getattr(transformation_plan, "resolved_query", None)
                if transformation_plan is not None
                else None
            )
            orig_q = str(
                resolved_tp_q
                or getattr(validated_query, "normalized_query", None)
                or getattr(validated_query, "original_query", "")
            )
            # Ensure dense candidate recall is sufficient for single-chunk facts and multi-item aggregations alike
            top_k = max(int(top_k or 10), 16)
            raw_roles = getattr(validated_query, "user_roles", None)
            if not raw_roles:
                single_role = getattr(validated_query, "user_role", None)
                raw_roles = [single_role] if single_role else ["user"]
            user_roles = tuple(str(r) for r in raw_roles if r)
            raw_groups = getattr(validated_query, "group_ids", None)
            if not raw_groups and getattr(validated_query, "metadata", None) is not None:
                raw_groups = (validated_query.metadata.document_access_scope or {}).get("group_ids", [])
            group_ids = tuple(str(g) for g in (raw_groups or []))

            # Extract Agent 6 KB & decomposition/fusion flags safely
            kb_ids: List[str] = []
            auth_docs = list(document_filters or [])
            decomp_req = False
            fusion_req = False
            mode = "Dense"

            if routing_plan is not None:
                exec_plan = getattr(routing_plan, "execution_plan", None)
                qp = getattr(routing_plan, "query_processing", None)
                if exec_plan is not None:
                    kb_ids = list(getattr(exec_plan, "knowledge_base_ids", []) or [])
                    if not auth_docs:
                        auth_docs = list(getattr(exec_plan, "document_ids", []) or [])
                if qp is not None:
                    decomp_req = bool(getattr(qp, "decomposition_required", False))
                    fusion_req = bool(getattr(qp, "rag_fusion_required", False))

            # Build queries from Agent 7 TransformedQueryRecord + optional HyDE passages
            dense_queries: List[DenseQueryItem] = []
            if transformation_plan is not None:
                a7_queries = list(getattr(transformation_plan, "queries", []) or [])
                a7_exec = getattr(transformation_plan, "execution_plan", None)
                if a7_exec is not None:
                    mode = str(getattr(a7_exec, "retrieval_mode", None) or mode)
                    if not kb_ids:
                        kb_ids = list(getattr(a7_exec, "knowledge_base_ids", []) or [])

                for qrec in a7_queries:
                    if not getattr(qrec, "retrieval_enabled", True):
                        continue
                    q_type_val = getattr(getattr(qrec, "query_type", None), "value", None) or str(getattr(qrec, "query_type", ""))
                    if q_type_val.lower() == "sparse":
                        continue
                    method_val = getattr(getattr(qrec, "transformation_method", None), "value", None) or str(
                        getattr(qrec, "transformation_method", "original")
                    )
                    mapped_type = _map_method_to_query_type(method_val)
                    if mapped_type == "decomposed":
                        decomp_req = True
                    if mapped_type == "rag_fusion":
                        fusion_req = True
                    dense_queries.append(
                        DenseQueryItem(
                            query_id=str(qrec.query_id),
                            parent_query_id=str(getattr(qrec, "parent_query_id", "") or "") or None,
                            original_query_id=str(getattr(qrec, "original_query_id", "") or "") or None,
                            text=str(qrec.query_text),
                            type=mapped_type,
                            priority=int(getattr(qrec, "priority", 1) or 1),
                        )
                    )

                for hp in list(getattr(transformation_plan, "hyde_passages", []) or []):
                    pre_vec = getattr(hp, "embedding_vector", None) or None
                    dense_queries.append(
                        DenseQueryItem(
                            query_id=str(hp.passage_id),
                            parent_query_id=str(getattr(hp, "parent_query_id", "") or "") or None,
                            original_query_id=str(getattr(hp, "original_query_id", "") or "") or None,
                            text=str(hp.hypothetical_text),
                            type="hyde",
                            priority=3,
                            precomputed_vector=pre_vec if pre_vec else None,
                        )
                    )

            if not dense_queries:
                dense_queries.append(
                    DenseQueryItem(
                        query_id="Q-ORIG-01",
                        original_query_id="Q-ORIG-01",
                        text=orig_q,
                        type="original",
                        priority=1,
                    )
                )

            verified_scope = TrustedAuthorizationContext(
                tenant_id=tenant_id,
                user_id=user_id,
                user_roles=user_roles,
                group_ids=group_ids,
                allowed_classifications=("public", "internal")
                if all(r.lower() in {"user", "employee", "viewer", "editor"} for r in user_roles)
                else ("public", "internal", "confidential", "restricted"),
                enforce_document_acl=True,
            )

            req = DenseRetrievalRequest(
                request_id=req_id,
                trace_id=trace_id,
                tenant_id=tenant_id,
                user_id=user_id,
                conversation_id=conv_id,
                original_query=orig_q,
                queries=dense_queries[: settings.MAX_QUERIES_PER_REQUEST],
                knowledge_base_ids=kb_ids,
                document_filters=auth_docs,
                decomposition_required=decomp_req,
                rag_fusion_required=fusion_req,
                retrieval_preferences=RetrievalPreferencesSchema(
                    mode=mode,
                    top_k=top_k,
                    parent_expansion=parent_expansion,
                    representation=(
                        RepresentationMode.CHILD_WITH_PARENT
                        if parent_expansion
                        else RepresentationMode.CHILD
                    ),
                    collection_name=collection_name,
                ),
                authorized_scope=verified_scope,
            )

            svc = service or cls.get_service()
            return svc.execute(db, req, verified_identity=verified_scope)
        finally:
            if own_session:
                db.close()

    @classmethod
    def retrieve(
        cls,
        *,
        db_session: Session,
        request: DenseRetrievalRequest,
        verified_identity: Optional[TrustedAuthorizationContext] = None,
        service: Optional[DenseRetrievalService] = None,
    ) -> DenseRetrievalResponse:
        svc = service or cls.get_service()
        return svc.execute(db_session, request, verified_identity=verified_identity)
