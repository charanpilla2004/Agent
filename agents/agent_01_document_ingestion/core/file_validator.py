"""File safety, extension, and format validation."""
from pathlib import Path
from multi_agent_rag.services.agent_01_document_ingestion.app.config import settings
from multi_agent_rag.services.agent_01_document_ingestion.app.core.file_detector import FileDetector
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.security.malware_scanner import (
    MalwareScanner,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.security.processing_limits import (
    ProcessingLimits,
)
from multi_agent_rag.shared.common.errors import UnsupportedFileTypeError, ValidationError


class FileValidator:
    """Validates incoming documents against size, extension, MIME, and malware policies."""

    def __init__(self, limits: ProcessingLimits | None = None):
        self.limits = limits or ProcessingLimits(
            max_file_size_bytes=settings.MAX_FILE_SIZE_MB * 1024 * 1024,
            max_tenant_daily_pages=settings.MAX_DAILY_INGESTION_PAGES_PER_TENANT,
        )

    def validate(self, file_path: Path, original_filename: str) -> str:
        """Performs full validation suite on candidate file. Returns detected MIME type."""
        # 1. Check file existence and size
        if not file_path.exists():
            raise ValidationError(f"File not found: {file_path}")

        file_size = file_path.stat().st_size
        if file_size == 0:
            raise ValidationError("Uploaded file is empty (0 bytes)")

        self.limits.check_file_size(file_size)

        # 2. Check extension
        ext = file_path.suffix.lstrip(".").lower()
        if not ext and original_filename:
            ext = Path(original_filename).suffix.lstrip(".").lower()

        if ext not in settings.allowed_extensions_set:
            raise UnsupportedFileTypeError(
                f"File extension '.{ext}' is not supported. Allowed: {settings.ALLOWED_EXTENSIONS}"
            )

        # 3. Detect MIME type
        detected_mime = FileDetector.detect_mime_type(file_path, filename_hint=original_filename)

        # 4. Security & malware inspection
        if settings.ENABLE_VIRUS_SCAN:
            MalwareScanner.scan_file(file_path)

        logger.info(
            "File '%s' successfully validated. Detected MIME: %s, size: %d bytes",
            original_filename,
            detected_mime,
            file_size,
        )
        return detected_mime

