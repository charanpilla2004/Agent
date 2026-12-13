"""Tenant isolation rules ensuring data and file sandboxing across tenants."""
from pathlib import Path
from multi_agent_rag.shared.common.errors import TenantAccessDeniedError


class TenantIsolationManager:
    """Enforces strict tenant scoping across files, database operations, and object storage."""

    @staticmethod
    def get_tenant_upload_dir(base_dir: Path, tenant_id: str) -> Path:
        """Returns isolated directory path for the tenant."""
        clean_tenant = "".join(c for c in tenant_id if c.isalnum() or c in ("-", "_"))
        if not clean_tenant:
            clean_tenant = "default_tenant"
        tenant_path = base_dir / clean_tenant
        tenant_path.mkdir(parents=True, exist_ok=True)
        return tenant_path

    @staticmethod
    def validate_tenant_access(requested_tenant: str, target_tenant: str) -> None:
        """Validates that a caller has access to the target tenant resource."""
        if requested_tenant != target_tenant and requested_tenant != "master_admin":
            raise TenantAccessDeniedError(
                f"Access denied: caller tenant '{requested_tenant}' cannot access resource owned by '{target_tenant}'"
            )

