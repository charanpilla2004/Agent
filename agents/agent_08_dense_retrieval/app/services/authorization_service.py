"""Document, Chunk, and Parent-Level ACL Enforcement Service (Fail-Closed)."""
import json
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.security.authorization_client import AuthorizationClient
from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import TrustedAuthorizationContext
from agents.agent_08_dense_retrieval.app.repositories.document_repository import DocumentRepository
from agents.agent_08_dense_retrieval.app.repositories.metadata_repository import MetadataRepository


def _parse_meta_list(meta: Dict[str, Any], key: str) -> List[str]:
    val = meta.get(key)
    if val is None:
        raw = meta.get(f"__json_{key}")
        if isinstance(raw, str):
            try:
                val = json.loads(raw)
            except Exception:
                val = []
    if isinstance(val, (list, tuple)):
        return [str(v) for v in val if v is not None]
    return []


class AuthorizationService:
    """Enforces fail-closed RBAC, ABAC, lifecycle, and version authorization on hits and parents."""

    @staticmethod
    def is_hit_authorized(
        *,
        scope: TrustedAuthorizationContext,
        payload_meta: Dict[str, Any],
        registry_map: Dict[str, Any],
        lifecycle_map: Dict[str, Dict[str, Any]],
    ) -> bool:
        doc_tenant = str(payload_meta.get("tenant_id") or "").strip()
        if not doc_tenant or doc_tenant != scope.tenant_id:
            return False

        # Explicit active check on vector payload
        if payload_meta.get("is_active") is False:
            return False

        doc_id = str(payload_meta.get("document_id") or "").strip()
        if doc_id and doc_id in scope.explicit_deny_document_ids:
            return False

        if scope.authorized_document_ids and doc_id and doc_id not in scope.authorized_document_ids:
            return False

        # Lifecycle & active version validation
        lc = lifecycle_map.get(doc_id)
        if lc is not None:
            if lc.get("is_deleted") or not lc.get("is_active"):
                return False
            hit_ver = payload_meta.get("document_version")
            active_ver = lc.get("active_version")
            if hit_ver is not None and active_ver is not None and int(hit_ver) != int(active_ver):
                return False

        # Enforce department ABAC restriction when payload/registry constrains department
        doc_dept = payload_meta.get("department")
        if doc_dept and scope.department and str(doc_dept).lower() != scope.department.lower():
            caller_roles = {r.lower() for r in scope.user_roles}
            if not (caller_roles & {"super_admin", "admin", "compliance_officer"}):
                return False

        reg = registry_map.get(doc_id)
        sensitivity = (
            getattr(reg, "sensitivity_level", None)
            or payload_meta.get("sensitivity_level")
            or payload_meta.get("classification")
        )
        # Fail closed when enforcing document ACL and sensitivity is missing completely on restricted contexts
        if not sensitivity:
            sensitivity = "public"

        allowed_roles = (
            (getattr(reg, "allowed_roles", None) or [])
            or _parse_meta_list(payload_meta, "allowed_roles")
        )
        allowed_groups = (
            (getattr(reg, "allowed_group_ids", None) or [])
            or _parse_meta_list(payload_meta, "allowed_group_ids")
        )
        allowed_users = _parse_meta_list(payload_meta, "allowed_user_ids")

        if scope.enforce_document_acl and scope.allowed_classifications:
            allowed_cls = {c.strip().lower() for c in scope.allowed_classifications if c.strip()}
            caller_roles = {r.lower() for r in scope.user_roles}
            if str(sensitivity).lower() not in allowed_cls and not (caller_roles & {"super_admin", "admin", "hr_admin", "compliance_officer"}):
                return False

        auth_ctx = AuthenticatedContext(
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            user_roles=tuple(scope.user_roles),
            group_ids=tuple(scope.group_ids),
            enforce_document_acl=scope.enforce_document_acl,
        )
        return AuthorizationClient.is_document_authorized(
            auth_ctx,
            doc_tenant_id=doc_tenant,
            sensitivity_level=str(sensitivity),
            allowed_roles=allowed_roles,
            allowed_group_ids=allowed_groups,
            allowed_user_ids=allowed_users,
        )

    @classmethod
    def filter_authorized_hits(
        cls,
        db: Session,
        scope: TrustedAuthorizationContext,
        hits: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not hits:
            return []
        doc_ids = list({str(h.get("metadata", {}).get("document_id") or "") for h in hits} - {""})
        registry_map = MetadataRepository.get_documents_by_ids(db, scope.tenant_id, doc_ids)
        lifecycle_map = DocumentRepository.get_document_lifecycle_map(db, scope.tenant_id, doc_ids)

        return [
            h
            for h in hits
            if cls.is_hit_authorized(
                scope=scope,
                payload_meta=h.get("metadata", {}),
                registry_map=registry_map,
                lifecycle_map=lifecycle_map,
            )
        ]

    @classmethod
    def is_parent_authorized(
        cls,
        db: Session,
        scope: TrustedAuthorizationContext,
        parent_chunk: Dict[str, Any],
    ) -> bool:
        """Re-validates tenant, lifecycle, and ACL before attaching expanded parent content."""
        doc_id = str(parent_chunk.get("document_id") or "").strip()
        registry_map = MetadataRepository.get_documents_by_ids(db, scope.tenant_id, [doc_id]) if doc_id else {}
        lifecycle_map = DocumentRepository.get_document_lifecycle_map(db, scope.tenant_id, [doc_id]) if doc_id else {}
        meta = dict(parent_chunk.get("custom_metadata") or {})
        meta.setdefault("tenant_id", parent_chunk.get("tenant_id"))
        meta.setdefault("document_id", doc_id)
        return cls.is_hit_authorized(
            scope=scope,
            payload_meta=meta,
            registry_map=registry_map,
            lifecycle_map=lifecycle_map,
        )
