"""Embedding Model Configuration Resolver for Agent 8."""
from typing import Dict, Optional
from sqlalchemy.orm import Session

from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import EmbeddingModelConfig
from agents.agent_08_dense_retrieval.app.core.config import DEFAULT_EMBEDDING_MODELS, settings
from agents.agent_08_dense_retrieval.app.core.exceptions import DenseConfigurationError
from agents.agent_08_dense_retrieval.app.repositories.collection_repository import CollectionRepository


class EmbeddingConfigResolver:
    """Resolves and validates active embedding model configuration compatible with indexed vectors."""

    def __init__(self, registry_override: Optional[Dict[str, dict]] = None):
        self._registry = dict(DEFAULT_EMBEDDING_MODELS)
        if registry_override:
            self._registry.update(registry_override)

    def resolve(
        self,
        db: Session,
        *,
        tenant_id: str,
        requested_model_id: Optional[str] = None,
        requested_collection: Optional[str] = None,
    ) -> EmbeddingModelConfig:
        # Lookup model by explicit model_id or match active collection index metadata
        if requested_model_id:
            raw = self._registry.get(requested_model_id)
            if raw is None:
                raise DenseConfigurationError(f"Unknown embedding model_id '{requested_model_id}'.")
            cfg = EmbeddingModelConfig(**raw)
            if cfg.status.upper() != "ACTIVE":
                raise DenseConfigurationError(
                    f"Embedding model '{cfg.model_id}' is inactive (status={cfg.status})."
                )
            return cfg

        index_meta = CollectionRepository.get_latest_index_metadata(
            db, tenant_id, collection_name=requested_collection
        )
        if index_meta:
            model_name = index_meta["model_name"]
            for raw in self._registry.values():
                if raw["model_name"] == model_name:
                    cfg = EmbeddingModelConfig(**raw)
                    if cfg.dimensions != int(index_meta["dimension"]):
                        raise DenseConfigurationError(
                            f"Embedding model dimension {cfg.dimensions} != indexed dimension {index_meta['dimension']}."
                        )
                    return cfg
            return EmbeddingModelConfig(
                model_id="indexed-custom",
                model_name=model_name,
                model_version="1.0",
                dimensions=int(index_meta["dimension"]),
                distance_metric="Cosine",
                provider=settings.EMBEDDING_PROVIDER,
                query_instruction="",
                collection_name=index_meta["collection_name"],
                status="ACTIVE",
            )

        # Default configured Agent 4/8 embedding model
        default_raw = self._registry.get("bge-small")
        if default_raw and default_raw["model_name"] == settings.EMBEDDING_MODEL:
            return EmbeddingModelConfig(**default_raw)

        return EmbeddingModelConfig(
            model_id="default",
            model_name=settings.EMBEDDING_MODEL,
            model_version=settings.EMBEDDING_MODEL_VERSION,
            dimensions=settings.EMBEDDING_DIMENSIONS,
            distance_metric="Cosine",
            provider=settings.EMBEDDING_PROVIDER,
            query_instruction="Represent this sentence for searching relevant passages: ",
            collection_name=requested_collection or settings.COLLECTION_NAME,
            status="ACTIVE",
        )
