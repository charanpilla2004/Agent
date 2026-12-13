"""Index repository persisting VectorIndexManifest to disk and filesystem."""
import json
import logging
from pathlib import Path
from typing import Optional

from agents.agent_04_indexing_embedding.app.config import settings
from agents.agent_04_indexing_embedding.app.schemas.output_schema import VectorIndexManifest

logger = logging.getLogger(__name__)


class IndexRepository:
    """Manages disk persistence for VectorIndexManifest artifacts."""

    def __init__(self, base_path: Optional[Path] = None):
        self._storage_path = base_path or settings.indexes_storage_path
        self._storage_path.mkdir(parents=True, exist_ok=True)

    def save(self, manifest: VectorIndexManifest) -> Path:
        """Saves VectorIndexManifest JSON to tenant directory."""
        tenant_dir = self._storage_path / manifest.tenant_id
        tenant_dir.mkdir(parents=True, exist_ok=True)
        file_path = tenant_dir / f"{manifest.document_id}_index.json"
        
        data = manifest.model_dump(mode="json")
        file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.info("Persisted VectorIndexManifest to %s", file_path)
        return file_path

    def get_by_id(self, document_id: str, tenant_id: str = "default_tenant") -> Optional[VectorIndexManifest]:
        """Loads VectorIndexManifest JSON from disk."""
        file_path = self._storage_path / tenant_id / f"{document_id}_index.json"
        if not file_path.exists():
            return None
        try:
            return VectorIndexManifest.model_validate_json(file_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.error("Error reading index manifest at %s: %s", file_path, e)
            return None
