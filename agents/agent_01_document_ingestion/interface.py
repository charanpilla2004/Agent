"""Agent 01: Multimodal Document Ingestion Interface.
Entry point interface for uploading, validating, and extracting raw documents into canonical DocumentManifest.
"""
from pathlib import Path
from typing import Any, Optional
from shared.schemas.manifest import DocumentManifest


class Agent01Interface:
    """Consumes raw files, executes multimodal ingestion pipeline, and emits DocumentManifest."""

    @classmethod
    def get_manifest(cls, document_id: str, tenant_id: str = "default_tenant") -> Optional[DocumentManifest]:
        """Loads DocumentManifest from storage."""
        from multi_agent_rag.services.agent_01_document_ingestion.app.core.document_registry import DocumentRegistry
        return DocumentRegistry.get_manifest(document_id, tenant_id)

    @classmethod
    def validate_file(cls, file_path: Path) -> dict[str, Any]:
        """Validates file format, size, and integrity."""
        from multi_agent_rag.services.agent_01_document_ingestion.app.core.file_validator import FileValidator
        validator = FileValidator()
        return validator.validate(file_path)
