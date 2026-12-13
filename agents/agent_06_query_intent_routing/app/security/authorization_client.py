"""User-level document ACL and tool permission verification helpers."""
from typing import Any, Iterable, Sequence

from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext

_PRIVILEGED_ROLES = {"super_admin", "admin", "compliance_officer", "hr_admin", "finance_admin"}
_CONFIDENTIAL_ROLES = _PRIVILEGED_ROLES | {"manager", "executive", "confidential_reader"}


class AuthorizationClient:
    """Evaluates document-level ACLs and tool RBAC against verified AuthenticatedContext."""

    @staticmethod
    def is_document_authorized(
        context: AuthenticatedContext,
        *,
        doc_tenant_id: str,
        sensitivity_level: str = "public",
        allowed_roles: Sequence[str] = (),
        allowed_group_ids: Sequence[str] = (),
        allowed_user_ids: Sequence[str] = (),
    ) -> bool:
        """Enforces strict tenant isolation + sensitivity/role/group ACLs."""
        if str(doc_tenant_id).strip() != context.tenant_id:
            return False

        if not context.enforce_document_acl:
            return True

        caller_roles = {r.lower() for r in context.user_roles}
        caller_groups = set(context.group_ids)

        # Explicit user allowlist override when defined
        if allowed_user_ids and context.user_id in allowed_user_ids:
            return True

        sensitivity = (sensitivity_level or "public").strip().lower()

        if allowed_roles:
            normalized_allowed = {str(r).strip().lower() for r in allowed_roles if str(r).strip()}
            if not (caller_roles & normalized_allowed):
                if "super_admin" not in caller_roles:
                    return False

        if allowed_group_ids:
            normalized_groups = {str(g).strip() for g in allowed_group_ids if str(g).strip()}
            if not (caller_groups & normalized_groups):
                if not (caller_roles & _PRIVILEGED_ROLES):
                    return False

        if sensitivity in {"confidential", "restricted", "secret"}:
            # Confidential docs require explicit role/group/user match or privileged role
            has_explicit_acl = bool(allowed_roles or allowed_group_ids or allowed_user_ids)
            if has_explicit_acl:
                return True  # already passed explicit role/group/user check above
            return bool(caller_roles & _CONFIDENTIAL_ROLES)

        return True

    @staticmethod
    def is_tool_authorized(
        context: AuthenticatedContext,
        required_permissions: Iterable[str],
    ) -> bool:
        """Checks whether caller roles satisfy all required permissions for an allowlisted tool."""
        reqs = {str(p).strip().lower() for p in required_permissions if str(p).strip()}
        if not reqs:
            return True

        caller_roles = {r.lower() for r in context.user_roles}
        if "super_admin" in caller_roles or "admin" in caller_roles:
            return True

        # Map canonical roles -> implicit permission scopes
        role_perms: set[str] = set(caller_roles)
        if caller_roles & {"user", "employee", "editor", "viewer"}:
            role_perms.update({"read:public_metrics", "read:hr_self", "query:read_only"})
        if caller_roles & {"analyst", "manager", "finance", "hr", "sales"}:
            role_perms.update({"read:analytics", "read:finance", "read:hr", "read:sales", "read:public_metrics", "query:read_only"})
        if "finance" in caller_roles:
            role_perms.add("tool:finance_sql")
        if "hr" in caller_roles:
            role_perms.add("tool:hr_sql")

        return reqs.issubset(role_perms)
