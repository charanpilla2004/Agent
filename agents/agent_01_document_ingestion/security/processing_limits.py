"""Enforces document size, page count, and rate limits per tenant."""
from multi_agent_rag.shared.common.errors import ValidationError


class ProcessingLimits:
    """Enforces quota and throughput thresholds."""

    def __init__(
        self,
        max_file_size_bytes: int = 100 * 1024 * 1024,
        max_pages: int = 1000,
        max_tenant_daily_pages: int = 10000,
    ):
        self.max_file_size_bytes = max_file_size_bytes
        self.max_pages = max_pages
        self.max_tenant_daily_pages = max_tenant_daily_pages

    def check_file_size(self, size_bytes: int) -> None:
        """Validates that file does not exceed maximum upload threshold."""
        if size_bytes > self.max_file_size_bytes:
            mb_actual = size_bytes / (1024 * 1024)
            mb_max = self.max_file_size_bytes / (1024 * 1024)
            raise ValidationError(
                f"File size {mb_actual:.1f}MB exceeds configured limit of {mb_max:.1f}MB"
            )

    def check_page_count(self, page_count: int) -> None:
        """Validates that document page count does not exceed threshold."""
        if page_count > self.max_pages:
            raise ValidationError(
                f"Document page count ({page_count}) exceeds maximum allowed limit ({self.max_pages})"
            )

