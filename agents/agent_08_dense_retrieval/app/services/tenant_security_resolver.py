"""Server-Side Tenant & Authorization Scope Resolver for Agent 8 (Fail-Closed)."""
from typing import Optional
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.security.authorization_client import AuthorizationClient
from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseRetrievalRequest,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.core.exceptions import DenseAccessDeniedError
from agents.agent_08_dense_retrieval.app.repositories.metadata_repository import MetadataRepository


class TenantSecurityResolver:
    """Resolves verified multi-tenant and document-level authorization scope."""

    @staticmethod
    def resolve_scope(
        db: Session,
        request: DenseRetrievalRequest,
        *,
        verified_identity: Optional[TrustedAuthorizationContext] = None,
    ) -> TrustedAuthorizationContext:
        """Builds fail-closed authorization context from verified server identity + DB metadata."""
        base_ctx = verified_identity or request.authorized_scope
        if base_ctx is None:
            raise DenseAccessDeniedError(
                "Missing verified server authorization context; fail-closed denial enforced."
            )

        # Reject cross-tenant or user-impersonation mismatches immediately
        if base_ctx.tenant_id.strip() != request.tenant_id.strip():
            raise DenseAccessDeniedError(
                f"Tenant isolation violation: verified tenant '{base_ctx.tenant_id}' != request tenant '{request.tenant_id}'."
            )
        if base_ctx.user_id.strip() != request.user_id.strip():
            raise DenseAccessDeniedError(
                f"User ownership violation: verified user '{base_ctx.user_id}' != request user '{request.user_id}'."
            )

        auth_ctx = AuthenticatedContext(
            tenant_id=base_ctx.tenant_id,
            user_id=base_ctx.user_id,
            user_roles=tuple(base_ctx.user_roles),
            group_ids=tuple(base_ctx.group_ids),
            enforce_document_acl=base_ctx.enforce_document_acl,
        )

        # Inspect tenant's registered documents & KBs from PostgreSQL/SQLite registry
        tenant_docs = MetadataRepository.get_active_documents_for_tenant(
            db,
            base_ctx.tenant_id,
            kb_ids=request.knowledge_base_ids or None,
        )

        allowed_kbs: set[str] = set()
        allowed_docs: set[str] = set()
        denied_docs: set[str] = set(base_ctx.explicit_deny_document_ids)

        for doc in tenant_docs:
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

        # Merge pre-authorized scope restrictions (intersection if explicitly narrowed)
        if base_ctx.authorized_knowledge_base_ids:
            pre_kbs = set(base_ctx.authorized_knowledge_base_ids)
            allowed_kbs = allowed_kbs & pre_kbs if allowed_kbs else pre_kbs
        elif request.knowledge_base_ids and not tenant_docs:
            # No registry entries yet, but request asks for specific KBs
            allowed_kbs = set(request.knowledge_base_ids)

        if base_ctx.authorized_document_ids:
            pre_docs = set(base_ctx.authorized_document_ids)
            allowed_docs = allowed_docs & pre_docs if allowed_docs else pre_docs

        return TrustedAuthorizationContext(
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
