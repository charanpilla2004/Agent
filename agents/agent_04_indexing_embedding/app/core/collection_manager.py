"""Step 8: ChromaDB Collection & Metadata Index Management.
Ensures vector collections exist with cosine metric, 384 dimensions, and metadata filters.
"""
from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class CollectionConfig:
    """Configuration contract for vector collections."""
    collection_name: str = "rag_chunks_bge_small_v1"
    dimension: int = 384
    distance: str = "Cosine"
    indexed_fields: List[str] = None

    def __post_init__(self):
        if self.indexed_fields is None:
            self.indexed_fields = [
                "tenant_id",
                "document_id",
                "document_version",
                "is_active",
                "chunk_id",
            ]


class CollectionManager:
    """Manages collection lifecycle and metadata indexing rules for ChromaDB."""

    def __init__(self, config: Optional[CollectionConfig] = None):
        self.config = config or CollectionConfig()

    def get_collection_spec(self) -> Dict[str, Any]:
        """Returns standard collection specification."""
        return {
            "name": self.config.collection_name,
            "vectors_config": {
                "size": self.config.dimension,
                "distance": self.config.distance,
            },
            "payload_indexes": self.config.indexed_fields,
        }
