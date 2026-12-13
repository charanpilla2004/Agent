"""Repository coordinating artifact persistence (raw files, manifests, and images)."""
import json
from pathlib import Path
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.storage.object_storage import (
    BaseObjectStorage,
    get_storage_engine,
)
from multi_agent_rag.shared.schemas.manifest import DocumentManifest


class ArtifactRepository:
    """High-level abstraction for saving and retrieving document artifacts."""

    def __init__(self, storage: BaseObjectStorage | None = None):
        self.storage = storage or get_storage_engine()

    def save_raw_document(self, tenant_id: str, document_id: str, filename: str, content: bytes) -> str:
        """Stores the uploaded raw source document."""
        key = f"tenants/{tenant_id}/documents/{document_id}/raw/{filename}"
        return self.storage.put_object(key, content)

    def save_manifest(self, manifest: DocumentManifest) -> str:
        """Serializes and saves the final DocumentManifest."""
        key = f"tenants/{manifest.tenant_id}/documents/{manifest.document_id}/manifest.json"
        manifest_json = manifest.model_dump_json(indent=2).encode("utf-8")
        return self.storage.put_object(key, manifest_json, content_type="application/json")

    def get_manifest(self, tenant_id: str, document_id: str) -> DocumentManifest | None:
        """Retrieves and deserializes the DocumentManifest."""
        key = f"tenants/{tenant_id}/documents/{document_id}/manifest.json"
        if not self.storage.exists(key):
            return None
        raw_bytes = self.storage.get_object(key)
        data = json.loads(raw_bytes.decode("utf-8"))
        return DocumentManifest.model_validate(data)

    def save_image_artifact(
        self,
        tenant_id: str,
        document_id: str,
        image_name: str,
        image_bytes: bytes,
        content_type: str = "image/png",
    ) -> str:
        """Stores an extracted image or chart."""
        key = f"tenants/{tenant_id}/documents/{document_id}/images/{image_name}"
        return self.storage.put_object(key, image_bytes, content_type=content_type)

