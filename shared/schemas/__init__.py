"""Shared schemas across the multi-agent system."""
from multi_agent_rag.shared.schemas.manifest import (
    BoundingBox,
    DocumentManifest,
    ElementReference,
    ExtractionQualityMetrics,
    PageManifest,
    StorageArtifacts,
)

__all__ = [
    "BoundingBox",
    "ElementReference",
    "PageManifest",
    "ExtractionQualityMetrics",
    "StorageArtifacts",
    "DocumentManifest",
]

