"""Dynamic Vector Collection Resolver & Compatibility Validator for Agent 8."""
from typing import Optional
from sqlalchemy.orm import Session

from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import (
    CollectionInfo,
    EmbeddingModelConfig,
)
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.exceptions import (
    CollectionNotFoundError,
    DenseConfigurationError,
)
from agents.agent_08_dense_retrieval.app.repositories.collection_repository import CollectionRepository
from agents.agent_08_dense_retrieval.app.repositories.metadata_repository import MetadataRepository


class CollectionResolver:
    """Resolves and validates target vector collection configuration without silent fallback."""

    def __init__(self, collection_repo: Optional[CollectionRepository] = None):
        self.collection_repo = collection_repo or CollectionRepository()

    def resolve(
        self,
        db: Session,
        *,
        tenant_id: str,
        model_cfg: EmbeddingModelConfig,
        requested_collection: Optional[str] = None,
        knowledge_base_ids: Optional[list[str]] = None,
    ) -> CollectionInfo:
        target = (requested_collection or "").strip()
        if not target:
            tenant_collections = MetadataRepository.resolve_collections_for_tenant(
                db, tenant_id, kb_ids=knowledge_base_ids or None
            )
            if tenant_collections:
                target = tenant_collections[0]
            elif model_cfg.collection_name:
                target = model_cfg.collection_name
            else:
                target = settings.COLLECTION_NAME

        info = self.collection_repo.inspect_collection(target)
        if not info.exists:
            raise CollectionNotFoundError(target)
        if not info.is_active:
            raise DenseConfigurationError(f"Vector collection '{target}' is inactive or migrating.")

        if info.dimensions is not None and info.dimensions != model_cfg.dimensions:
            raise DenseConfigurationError(
                f"Vector dimension mismatch: collection '{target}' expects {info.dimensions}, model '{model_cfg.model_id}' produces {model_cfg.dimensions}."
            )

        if info.distance_metric and model_cfg.distance_metric:
            col_m = info.distance_metric.strip().lower()
            mod_m = model_cfg.distance_metric.strip().lower()
            if col_m != mod_m and not ({col_m, mod_m} <= {"cosine", "cos"}):
                raise DenseConfigurationError(
                    f"Distance metric mismatch on '{target}': collection='{col_m}' vs model='{mod_m}'."
                )

        return info
