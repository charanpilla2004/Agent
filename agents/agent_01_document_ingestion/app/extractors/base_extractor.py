"""Base extractor abstraction for document parsers."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from multi_agent_rag.shared.schemas.manifest import BoundingBox, ElementReference, PageManifest


@dataclass
class RawExtractionResult:
    """Intermediate data produced by document extractors."""
    total_pages: int
    pages: list[PageManifest] = field(default_factory=list)
    elements: list[ElementReference] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    engine_name: str = "base"


class BaseExtractor(ABC):
    """Abstract base class for all file format extractors."""

    @abstractmethod
    def extract(self, file_path: Path, **kwargs: Any) -> RawExtractionResult:
        """Parses document from path and produces normalized raw extraction result."""
        pass

