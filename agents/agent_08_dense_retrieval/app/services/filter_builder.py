"""Dynamic Qdrant-Compatible Security & Metadata Filter Builder for Agent 8."""
from typing import Any, List, Optional

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseRetrievalRequest,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import (
    FieldFilterClause,
    MatchAnyCondition,
    MatchExceptCondition,
    MatchValueCondition,
    RangeCondition,
    VectorFilterSpec,
)
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.exceptions import DenseAccessDeniedError, DenseValidationError


class DynamicFilterBuilder:
    """Builds un-overridable multi-tenant security filters plus allowlisted metadata conditions."""

    @staticmethod
    def build(
        *,
        scope: TrustedAuthorizationContext,
        request: DenseRetrievalRequest,
        has_registry_docs: bool = False,
    ) -> VectorFilterSpec:
        must: List[FieldFilterClause] = [
            FieldFilterClause(key="tenant_id", match=MatchValueCondition(value=scope.tenant_id)),
            FieldFilterClause(key="is_active", match=MatchValueCondition(value=True)),
        ]
        should: List[FieldFilterClause] = []
        must_not: List[FieldFilterClause] = []

        # Explicit deny list always enforced
        if scope.explicit_deny_document_ids:
            must_not.append(
                FieldFilterClause(
                    key="document_id",
                    match=MatchAnyCondition(any=list(scope.explicit_deny_document_ids)),
                )
            )

        requested_docs = [str(d).strip() for d in request.document_filters if str(d).strip()]
        authorized_docs = list(scope.authorized_document_ids)

        if has_registry_docs and not authorized_docs:
            # Tenant has registered docs, none authorized for this user/KB combination -> fail closed
            must.append(
                FieldFilterClause(
                    key="document_id",
                    match=MatchValueCondition(value="__UNAUTHORIZED_SCOPE_DENY__"),
                )
            )
        elif authorized_docs:
            target_docs = (
                [d for d in requested_docs if d in authorized_docs]
                if requested_docs
                else authorized_docs
            )
            if requested_docs and not target_docs:
                must.append(
                    FieldFilterClause(
                        key="document_id",
                        match=MatchValueCondition(value="__UNAUTHORIZED_DOC_DENY__"),
                    )
                )
            elif target_docs:
                must.append(FieldFilterClause(key="document_id", match=MatchAnyCondition(any=target_docs)))
        else:
            # No registry entries -> apply requested document_filters & KB filters directly on vector metadata
            if requested_docs:
                must.append(FieldFilterClause(key="document_id", match=MatchAnyCondition(any=requested_docs)))
            effective_kbs = list(scope.authorized_knowledge_base_ids) or list(request.knowledge_base_ids)
            if effective_kbs:
                must.append(
                    FieldFilterClause(key="knowledge_base_id", match=MatchAnyCondition(any=effective_kbs))
                )

        # Optional allowlisted metadata filters (cannot alter tenant_id, is_active, or deny clauses)
        allowlist = set(settings.ALLOWLISTED_FILTER_FIELDS)
        for field_key, raw_val in (request.metadata_filters or {}).items():
            if raw_val is None:
                continue
            if field_key in {"tenant_id", "user_id", "is_active", "allowed_roles", "allowed_group_ids"}:
                if field_key == "tenant_id" and str(raw_val).strip() != scope.tenant_id:
                    raise DenseAccessDeniedError("Attempted tenant_id override via metadata_filters rejected.")
                continue
            if field_key not in allowlist:
                raise DenseValidationError(f"Metadata filter field '{field_key}' is not allowlisted.")

            clause = DynamicFilterBuilder._parse_metadata_clause(field_key, raw_val)
            if clause is not None:
                must.append(clause)

        return VectorFilterSpec(must=must, should=should, must_not=must_not)

    @staticmethod
    def _parse_metadata_clause(key: str, raw_val: Any) -> Optional[FieldFilterClause]:
        if isinstance(raw_val, (str, int, float, bool)):
            return FieldFilterClause(key=key, match=MatchValueCondition(value=raw_val))
        if isinstance(raw_val, list):
            clean = [v for v in raw_val if v is not None]
            return FieldFilterClause(key=key, match=MatchAnyCondition(any=clean)) if clean else None
        if isinstance(raw_val, dict):
            if "not_in" in raw_val or "nin" in raw_val:
                vals = raw_val.get("not_in") or raw_val.get("nin") or []
                return FieldFilterClause(key=key, match=MatchExceptCondition(except_values=list(vals)))
            if any(op in raw_val for op in ("gte", "lte", "gt", "lt")):
                return FieldFilterClause(
                    key=key,
                    range=RangeCondition(
                        gte=raw_val.get("gte"),
                        lte=raw_val.get("lte"),
                        gt=raw_val.get("gt"),
                        lt=raw_val.get("lt"),
                    ),
                )
            if "eq" in raw_val:
                return FieldFilterClause(key=key, match=MatchValueCondition(value=raw_val["eq"]))
            if "in" in raw_val:
                return FieldFilterClause(key=key, match=MatchAnyCondition(any=list(raw_val["in"])))
        raise DenseValidationError(f"Unsupported filter structure for field '{key}'.")
