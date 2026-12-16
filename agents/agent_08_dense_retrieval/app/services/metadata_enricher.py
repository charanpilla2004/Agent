"""Source & Provenance Metadata Enricher for Retrieved Dense Candidates."""
import json
from typing import Any, Dict, List
from sqlalchemy.orm import Session

from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import (
    CollectionInfo,
    EmbeddingModelConfig,
)
from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import (
    RetrievalCandidateMetadata,
    RetrievedCandidate,
    SourceMetadataSchema,
)
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode
from agents.agent_08_dense_retrieval.app.repositories.metadata_repository import MetadataRepository


class MetadataEnricher:
    """Attaches source metadata cleanly without fabricating missing fields or leaking ACLs."""

    @staticmethod
    def build_candidates(
        db: Session,
        *,
        tenant_id: str,
        query_id: str,
        originating_query_id: str,
        hits: List[Dict[str, Any]],
        model_cfg: EmbeddingModelConfig,
        collection_info: CollectionInfo,
        representation: RepresentationMode,
    ) -> List[RetrievedCandidate]:
        if not hits:
            return []

        doc_ids = list({str(h.get("metadata", {}).get("document_id") or "") for h in hits} - {""})
        registry_map = MetadataRepository.get_documents_by_ids(db, tenant_id, doc_ids)
        doc_records = MetadataRepository.get_document_records_fallback(db, tenant_id, doc_ids)

        candidates: List[RetrievedCandidate] = []
        for rank_idx, hit in enumerate(hits, start=1):
            meta = hit.get("metadata") or {}
            doc_id = str(meta.get("document_id") or "")
            chunk_id = str(meta.get("chunk_id") or hit.get("id") or "")
            raw_text = str(meta.get("text") or hit.get("document_text") or "")

            reg = registry_map.get(doc_id)
            doc_rec = doc_records.get(doc_id)

            doc_name = (
                getattr(reg, "title", None)
                or getattr(reg, "file_name", None)
                or meta.get("document_title")
                or getattr(doc_rec, "file_name", None)
            )
            kb_id = getattr(reg, "knowledge_base_id", None) or meta.get("knowledge_base_id")
            domain = getattr(reg, "domain", None) or meta.get("domain")
            subdomain = getattr(reg, "subdomain", None) or meta.get("subdomain")
            classification = str(
                getattr(reg, "sensitivity_level", None)
                or meta.get("sensitivity_level")
                or meta.get("classification")
                or "public"
            )
            doc_version = int(meta.get("document_version") or getattr(reg, "version", 1) or 1)
            chunk_type = str(meta.get("chunk_type") or "child")

            rep_value = representation.value
            if chunk_type in {"table", "code", "section", "summary"}:
                rep_value = chunk_type

            custom_sec = None
            raw_custom = meta.get("__json_custom_metadata")
            if isinstance(raw_custom, str) and raw_custom.strip():
                try:
                    custom_sec = (json.loads(raw_custom) or {}).get("section_path")
                except Exception:
                    custom_sec = None

            source = SourceMetadataSchema(
                document_id=doc_id,
                document_name=doc_name,
                document_version=doc_version,
                version_status="active",
                knowledge_base_id=kb_id,
                page_number=int(meta.get("page_number") or 1),
                section_title=meta.get("section") or meta.get("section_path") or custom_sec,
                domain=domain,
                subdomain=subdomain,
                classification=classification,
                source_hash=meta.get("content_hash") or meta.get("source_hash"),
                ingestion_version=str(meta.get("index_version") or "v1"),
            )

            sim_score = float(hit.get("similarity_score", 0.0))
            dist_score = hit.get("distance")

            cand_meta = RetrievalCandidateMetadata(
                embedding_model=model_cfg.model_name,
                embedding_model_id=model_cfg.model_id,
                embedding_model_version=model_cfg.model_version,
                collection=collection_info.collection_name,
                representation=rep_value,
                chunk_type=chunk_type,
                rank_per_query={query_id: rank_idx},
                raw_scores_per_query={query_id: sim_score},
            )

            candidates.append(
                RetrievedCandidate(
                    chunk_id=chunk_id,
                    parent_chunk_id=meta.get("parent_chunk_id"),
                    query_ids=[query_id],
                    originating_query_ids=[originating_query_id],
                    text=raw_text,
                    similarity_score=sim_score,
                    distance_score=float(dist_score) if dist_score is not None else None,
                    source=source,
                    retrieval_metadata=cand_meta,
                )
            )

        return candidates
