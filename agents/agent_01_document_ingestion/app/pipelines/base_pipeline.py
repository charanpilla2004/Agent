"""Base pipeline interface for document extraction pipelines."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.base_extractor import (
    RawExtractionResult,
)


class BasePipeline(ABC):
    """Abstract execution pipeline for extracting and processing documents."""

    @abstractmethod
    def execute(
        self,
        file_path: Path,
        tenant_id: str,
        document_id: str,
        **kwargs: Any,
    ) -> RawExtractionResult:
        """Executes full pipeline stages on the document."""
        pass

