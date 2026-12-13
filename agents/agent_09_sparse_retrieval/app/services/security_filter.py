"""Fail-Closed Multi-Tenant Security & ACL Filter Resolver for Agent 9."""
from typing import Optional
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.security.authorization_client import AuthorizationClient
from agents.agent_08_dense_retrieval.app.repositories.metadata_repository import MetadataRepository
from agents.agent_09_sparse_retrieval.app.api.schemas.request_schema import (
    SparseAuthorizationContext,
    SparseRetrievalRequest,
)
from agents.agent_09_sparse_retrieval.app.core.exceptions import SparseAccessDeniedError
from database.models import SparseDocumentModel


class SparseSecurityFilter:
    """Enforces server-verified tenant, KB, lifecycle & RBAC/ABAC pre-filtering."""

    @staticmethod
    def resolve_scope(
        db: Session,
        request: SparseRetrievalRequest,
        *,
        verified_identity: Optional[SparseAuthorizationContext] = None,
    ) -> SparseAuthorizationContext:
        base_ctx = verified_identity or request.authorization_context
        if base_ctx is None:
            raise SparseAccessDeniedError(
                "Missing verified server authorization context; fail-closed denial enforced."
            )

        if base_ctx.tenant_id.strip() != request.tenant_id.strip():
            raise SparseAccessDeniedError(
                f"Tenant isolation violation: verified tenant '{base_ctx.tenant_id}' != request '{request.tenant_id}'."
            )
        if base_ctx.user_id.strip() != request.user_id.strip():
            raise SparseAccessDeniedError(
                f"User ownership violation: verified user '{base_ctx.user_id}' != request '{request.user_id}'."
            )

        # Reject attempts to tamper with tenant_id/is_active inside metadata_filters
        for forbidden_key, forbidden_val in (request.metadata_filters or {}).items():
            if forbidden_key == "tenant_id" and str(forbidden_val).strip() != base_ctx.tenant_id:
                raise SparseAccessDeniedError("metadata_filters cannot override server tenant_id.")
            if forbidden_key == "is_active" and forbidden_val is False:
                raise SparseAccessDeniedError("metadata_filters cannot reactivate deleted/inactive versions.")

        auth_ctx = AuthenticatedContext(
            tenant_id=base_ctx.tenant_id,
            user_id=base_ctx.user_id,
            user_roles=tuple(base_ctx.user_roles),
            group_ids=tuple(base_ctx.group_ids),
            enforce_document_acl=base_ctx.enforce_document_acl,
        )

        # Intersect requested KBs with active registry authorization when registry entries exist
        reg_docs = MetadataRepository.get_active_documents_for_tenant(
            db,
            base_ctx.tenant_id,
            kb_ids=request.knowledge_base_ids or None,
        )
        allowed_kbs: set[str] = set()
        allowed_docs: set[str] = set()
        denied_docs: set[str] = set(base_ctx.explicit_deny_document_ids)

        for doc in reg_docs:
            ok = AuthorizationClient.is_document_authorized(
                auth_ctx,
                doc_tenant_id=doc.tenant_id,
                sensitivity_level=doc.sensitivity_level,
                allowed_roles=doc.allowed_roles or (),
                allowed_group_ids=doc.allowed_group_ids or (),
            )
            if ok and doc.document_id not in denied_docs:
                allowed_docs.add(doc.document_id)
                if doc.knowledge_base_id:
                    allowed_kbs.add(doc.knowledge_base_id)
            else:
                denied_docs.add(doc.document_id)

        if base_ctx.authorized_knowledge_base_ids:
            pre_kbs = set(base_ctx.authorized_knowledge_base_ids)
            allowed_kbs = allowed_kbs & pre_kbs if allowed_kbs else pre_kbs
        elif request.knowledge_base_ids and not reg_docs:
            allowed_kbs = set(request.knowledge_base_ids)

        if base_ctx.authorized_document_ids:
            pre_docs = set(base_ctx.authorized_document_ids)
            allowed_docs = allowed_docs & pre_docs if allowed_docs else pre_docs

        return SparseAuthorizationContext(
            tenant_id=base_ctx.tenant_id,
            user_id=base_ctx.user_id,
            user_roles=base_ctx.user_roles,
            group_ids=base_ctx.group_ids,
            department=base_ctx.department,
            allowed_classifications=base_ctx.allowed_classifications,
            authorized_knowledge_base_ids=tuple(sorted(allowed_kbs)),
            authorized_document_ids=tuple(sorted(allowed_docs)),
            explicit_deny_document_ids=tuple(sorted(denied_docs)),
            enforce_document_acl=base_ctx.enforce_document_acl,
        )

    @staticmethod
    def is_record_authorized(scope: SparseAuthorizationContext, rec: SparseDocumentModel) -> bool:
        if rec.tenant_id != scope.tenant_id or not rec.is_active:
            return False
        if rec.document_status and rec.document_status.upper() == "DELETED":
            return False
        if rec.document_id in scope.explicit_deny_document_ids:
            return False
        if rec.department and scope.department and rec.department.lower() != scope.department.lower():
            caller_roles = {r.lower() for r in scope.user_roles}
            if not (caller_roles & {"super_admin", "admin", "compliance_officer"}):
                return False

        sensitivity = (rec.sensitivity_level or "public").lower()
        caller_roles = {r.lower() for r in scope.user_roles}
        if scope.enforce_document_acl and scope.allowed_classifications:
            allowed_cls = {c.strip().lower() for c in scope.allowed_classifications if c.strip()}
            if sensitivity not in allowed_cls and not (caller_roles & {"super_admin", "admin", "hr_admin", "compliance_officer"}):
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
            doc_tenant_id=rec.tenant_id,
            sensitivity_level=sensitivity,
            allowed_roles=rec.allowed_roles or (),
            allowed_group_ids=rec.allowed_group_ids or (),
        )
