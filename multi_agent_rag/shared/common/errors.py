"""Custom exceptions for the ingestion and multi-agent system."""
from typing import Any


class RAGException(Exception):
    """Base class for all multi-agent RAG exceptions."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class IngestionError(RAGException):
    """Base exception for document ingestion errors."""
    pass


class ValidationError(IngestionError):
    """Raised when file validation fails (type, size, malware, signature)."""
    pass


class UnsupportedFileTypeError(ValidationError):
    """Raised when file format is not supported."""
    pass


class MalwareDetectedError(ValidationError):
    """Raised when a security scanner detects a malicious file."""
    pass


class DocumentAnalysisError(IngestionError):
    """Raised during structural or page classification failures."""
    pass


class ExtractionError(IngestionError):
    """Raised when text/element extraction encounters an unrecoverable fault."""
    pass


class OCRError(ExtractionError):
    """Raised during OCR pipeline execution."""
    pass


class PipelineExecutionError(IngestionError):
    """Raised when a pipeline fails execution."""
    pass


class StorageError(RAGException):
    """Raised when database or object storage operations fail."""
    pass


class TenantAccessDeniedError(RAGException):
    """Raised when cross-tenant violation or permission check fails."""
    pass

