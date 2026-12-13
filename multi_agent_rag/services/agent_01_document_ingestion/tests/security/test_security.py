"""Security unit and integration tests for malware scanning, tenant isolation, and size limits."""
import tempfile
from pathlib import Path

try:
    import pytest
except ImportError:
    from contextlib import contextmanager
    class PytestMock:
        @staticmethod
        @contextmanager
        def raises(expected_exception, match=None):
            try:
                yield
            except expected_exception as e:
                if match and match not in str(e):
                    raise AssertionError(f"Expected '{match}' in exception, got '{e}'")
            else:
                raise AssertionError(f"Expected {expected_exception} was not raised")
    pytest = PytestMock()

from multi_agent_rag.services.agent_01_document_ingestion.app.security.access_control import (
    UserRole,
    get_current_auth,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.malware_scanner import (
    MalwareScanner,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.processing_limits import (
    ProcessingLimits,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.tenant_isolation import (
    TenantIsolationManager,
)
from multi_agent_rag.shared.common.errors import (
    MalwareDetectedError,
    TenantAccessDeniedError,
    ValidationError,
)


def test_malware_scanner_rejects_executable():
    with tempfile.NamedTemporaryFile(suffix=".bat") as f:
        with pytest.raises(MalwareDetectedError, match="Executable script"):
            MalwareScanner.scan_file(Path(f.name))


def test_tenant_isolation_prevents_unauthorized_cross_tenant_access():
    with pytest.raises(TenantAccessDeniedError):
        TenantIsolationManager.validate_tenant_access(
            requested_tenant="tenant_attacker",
            target_tenant="tenant_victim",
        )

    # Master admin is permitted
    TenantIsolationManager.validate_tenant_access(
        requested_tenant="master_admin",
        target_tenant="tenant_victim",
    )


def test_processing_limits_enforces_max_size():
    limits = ProcessingLimits(max_file_size_bytes=1024 * 1024)  # 1MB
    with pytest.raises(ValidationError, match="exceeds"):
        limits.check_file_size(2 * 1024 * 1024)
