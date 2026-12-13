"""Vector Collection & IndexJob Repository for Agent 8."""
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import CollectionInfo
from agents.agent_08_dense_retrieval.app.integrations.vector_store_client import VectorStoreClient
from database.models import IndexJobModel


class CollectionRepository:
    """Reads vector collection state and Agent 04 indexing metadata."""

    def __init__(self, vector_client: Optional[VectorStoreClient] = None):
        self.vector_client = vector_client or VectorStoreClient()

    def inspect_collection(self, collection_name: str) -> CollectionInfo:
        return self.vector_client.inspect_collection(collection_name)

    @staticmethod
    def get_latest_index_metadata(
        db: Session,
        tenant_id: str,
        collection_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        query = db.query(IndexJobModel).filter(
            IndexJobModel.tenant_id == tenant_id,
            IndexJobModel.status == "COMPLETED",
        )
        if collection_name:
            query = query.filter(IndexJobModel.collection_name == collection_name)
        job = query.order_by(IndexJobModel.created_at.desc()).first()
        if not job:
            return None
        return {
            "job_id": job.job_id,
            "collection_name": job.collection_name,
            "model_name": job.model_name,
            "dimension": int(job.dimension),
            "index_version": job.index_version,
            "document_version": int(job.document_version),
        }
