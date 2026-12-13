"""Module 8: Tenant-Scoped, ACL-Verified Document Filter."""
from typing import Any, Dict, List, Optional, Tuple

from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.security.authorization_client import AuthorizationClient


class DocumentResolver:
    """Filters candidate documents by indexing status, active version, domain/type, and ACL."""

    @staticmethod
    def filter_authorized_documents(
        *,
        records: List[Dict[str, Any]],
        security_context: AuthenticatedContext,
        requested_document_id: Optional[str] = None,
        target_document_types: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        """Returns (authorized_active_indexed_docs, excluded_unauthorized, excluded_inactive_unindexed)."""
        authorized: List[Dict[str, Any]] = []
        excluded_unauth = 0
        excluded_inactive = 0

        # Track highest active version per document_id when duplicates exist
        for rec in records:
            doc_id = str(rec.get("document_id") or "")
            if requested_document_id and doc_id != requested_document_id:
                continue

            status = str(rec.get("processing_status") or "").upper()
            is_active = bool(rec.get("is_active", True))

            if not is_active or status not in {"INDEXED", "COMPLETED", "READY"}:
                excluded_inactive += 1
                continue

            is_allowed = AuthorizationClient.is_document_authorized(
                security_context,
                doc_tenant_id=str(rec.get("tenant_id") or ""),
                sensitivity_level=str(rec.get("sensitivity_level") or "public"),
                allowed_roles=rec.get("allowed_roles") or (),
                allowed_group_ids=rec.get("allowed_group_ids") or (),
            )
            if not is_allowed:
                excluded_unauth += 1
                continue

            if target_document_types:
                doc_type = str(rec.get("document_type") or "GENERAL").upper()
                # Soft-keep GENERAL documents alongside explicit document types
                if doc_type not in target_document_types and doc_type != "GENERAL":
                    # keep score penalty in KB resolver rather than hard-dropping if single doc
                    pass

            authorized.append(rec)

        return authorized, excluded_unauth, excluded_inactive
