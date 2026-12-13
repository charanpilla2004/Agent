"""Full 12-Step Production Pipeline Orchestrator for Agent 04 Vector Indexing & Hybrid Search.
Orchestrates job management, input preparation, BGE embedding, deterministic point ID generation,
ChromaDB collection management, batch upserting, verification, and lifecycle versioning.
"""
from datetime import datetime, timezone
import logging
import time
from typing import Any, Dict, List, Optional, Union

from agents.agent_03_intelligent_chunking.app.schemas.output_schema import ChunkRegistryManifest
from agents.agent_04_indexing_embedding.app.config import settings
from agents.agent_04_indexing_embedding.app.core.dense_embedder import DenseEmbedder
from agents.agent_04_indexing_embedding.app.core.index_validator import IndexValidator
from agents.agent_04_indexing_embedding.app.core.input_builder import EmbeddingInputBuilder
from agents.agent_04_indexing_embedding.app.core.point_id_generator import PointIdGenerator
from agents.agent_04_indexing_embedding.app.core.sparse_indexer import SparseBM25Indexer
from agents.agent_04_indexing_embedding.app.core.tokenizer_service import TokenizerService
from agents.agent_04_indexing_embedding.app.core.vector_router import VectorStoreRouter
from agents.agent_04_indexing_embedding.app.repositories.index_repository import IndexRepository
from agents.agent_04_indexing_embedding.app.repositories.job_repository import JobRepository
from agents.agent_04_indexing_embedding.app.schemas.input_schema import EnrichedChunkRecord, IndexingRequest
from agents.agent_04_indexing_embedding.app.schemas.job_schema import JobStatus
from agents.agent_04_indexing_embedding.app.schemas.output_schema import (
    IndexingQualityMetrics,
    VectorIndexManifest,
)
from agents.agent_04_indexing_embedding.app.services.batch_processor import BatchProcessor
from agents.agent_04_indexing_embedding.app.services.index_verifier import IndexVerifier

logger = logging.getLogger(__name__)


class IndexingOrchestrator:
    """Executes the complete 12-step vector indexing lifecycle for enriched chunks."""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: Optional[int] = None,
    ):
        self.collection_name = collection_name or settings.collection_name
        self.model_name = model_name or settings.embedding_model
        self.dimension = dimension or settings.embedding_dimension
        self.batch_size = batch_size or settings.batch_size

        # Core Components
        self.input_builder = EmbeddingInputBuilder()
        self.tokenizer = TokenizerService(model_name=self.model_name, max_tokens=settings.max_input_tokens)
        self.embedder = DenseEmbedder(model_name=self.model_name, dimension=self.dimension)
        self.sparse_indexer = SparseBM25Indexer()
        self.validator = IndexValidator(expected_dimension=self.dimension)
        self.point_gen = PointIdGenerator()
        self.router = VectorStoreRouter()

        # Repositories & Services
        self.job_repo = JobRepository()
        self.index_repo = IndexRepository()
        self.batch_processor = BatchProcessor(
            embedder=self.embedder,
            validator=self.validator,
            router=self.router,
            batch_size=self.batch_size,
        )
        self.verifier = IndexVerifier(router=self.router)

    def _extract_raw_chunks(self, input_data: Any) -> tuple[str, str, int, str, List[Dict[str, Any]]]:
        """Normalizes various input formats into a canonical list of chunk dicts."""
        doc_id = ""
        tenant_id = "default_tenant"
        doc_version = 1
        index_version = "v1"
        raw_chunks: List[Dict[str, Any]] = []

        if isinstance(input_data, ChunkRegistryManifest):
            doc_id = input_data.document_id
            tenant_id = input_data.tenant_id
            doc_version = 1
            # Prefer child_chunks for granular semantic retrieval if dual hierarchy exists
            source_list = input_data.child_chunks if input_data.child_chunks else input_data.chunks
            for chk in source_list:
                chk_dict = chk.model_dump() if hasattr(chk, "model_dump") else dict(chk)
                raw_chunks.append({
                    "chunk_id": chk_dict.get("chunk_id") or chk_dict.get("id"),
                    "text": chk_dict.get("content") or chk_dict.get("text"),
                    "embedding_text": chk_dict.get("contextualized_content") or chk_dict.get("embedding_text"),
                    "document_title": getattr(input_data, "document_title", None) or chk_dict.get("document_title"),
                    "page_number": chk_dict.get("page_number", 1),
                    "section": chk_dict.get("section_path") or chk_dict.get("section"),
                    "source_type": "pdf",
                    "metadata": chk_dict.get("custom_metadata") or chk_dict.get("metadata") or {},
                })

        elif isinstance(input_data, IndexingRequest):
            doc_id = input_data.document_id
            tenant_id = input_data.tenant_id
            doc_version = input_data.document_version
            index_version = input_data.index_version
            for chk in input_data.chunks:
                raw_chunks.append(chk.model_dump())

        elif isinstance(input_data, dict):
            doc_id = input_data.get("document_id", "doc_unknown")
            tenant_id = input_data.get("tenant_id", "default_tenant")
            doc_version = int(input_data.get("document_version", 1))
            index_version = input_data.get("index_version", "v1")
            
            # Could be manifest dict or direct chunks dict
            chunks_list = input_data.get("child_chunks") or input_data.get("chunks") or []
            for chk in chunks_list:
                chk_dict = dict(chk)
                raw_chunks.append({
                    "chunk_id": chk_dict.get("chunk_id") or chk_dict.get("id"),
                    "text": chk_dict.get("content") or chk_dict.get("text"),
                    "embedding_text": chk_dict.get("contextualized_content") or chk_dict.get("embedding_text"),
                    "document_title": input_data.get("document_title") or chk_dict.get("document_title"),
                    "page_number": chk_dict.get("page_number", 1),
                    "section": chk_dict.get("section_path") or chk_dict.get("section"),
                    "source_type": chk_dict.get("source_type", "pdf"),
                    "metadata": chk_dict.get("custom_metadata") or chk_dict.get("metadata") or {},
                })

        return doc_id, tenant_id, doc_version, index_version, raw_chunks

    def process(self, input_data: Union[ChunkRegistryManifest, IndexingRequest, dict]) -> VectorIndexManifest:
        """Executes the full 12-step indexing pipeline."""
        start_time = time.perf_counter()
        doc_id, tenant_id, doc_version, index_version, raw_chunks = self._extract_raw_chunks(input_data)

        # -------------------------------------------------------------
        # STEP 1: INDEX JOB CREATION AND MANAGEMENT
        # -------------------------------------------------------------
        existing_job = self.job_repo.find_existing_job(
            tenant_id=tenant_id,
            document_id=doc_id,
            document_version=doc_version,
            index_version=index_version,
        )
        if existing_job and existing_job.status == JobStatus.COMPLETED.value:
            existing_manifest = self.index_repo.get_by_id(doc_id, tenant_id=tenant_id)
            if existing_manifest:
                chroma_count = self.router.count(
                    existing_manifest.dense_collection,
                    tenant_id=tenant_id,
                    document_id=doc_id,
                )
                if chroma_count > 0:
                    logger.info("Found existing completed index job for doc %s (idempotency hit, %d vectors)", doc_id, chroma_count)
                    return existing_manifest
                logger.warning("Index job %s marked COMPLETED but 0 vectors found in ChromaDB; re-indexing doc %s.", existing_job.job_id, doc_id)

        job_record = self.job_repo.create_job(
            tenant_id=tenant_id,
            document_id=doc_id,
            total_chunks=len(raw_chunks),
            document_version=doc_version,
            index_version=index_version,
            collection_name=self.collection_name,
            model_name=self.model_name,
            dimension=self.dimension,
        )
        job_id = job_record.job_id
        logger.info("Initiated index job %s for doc %s with %d chunks", job_id, doc_id, len(raw_chunks))

        try:
            # ---------------------------------------------------------
            # STEP 2: EMBEDDING INPUT PREPARATION & TOKEN VALIDATION
            # ---------------------------------------------------------
            self.job_repo.update_status(job_id, JobStatus.PREPARING)
            prepared_records: List[Dict[str, Any]] = []
            sample_point_ids: List[str] = []

            for idx, raw_chunk in enumerate(raw_chunks):
                prepared = self.input_builder.prepare_chunk_record(raw_chunk)
                
                # Step 4: Token-limit validation and bounding
                _, token_count, bounded_text = self.tokenizer.validate_and_bound(
                    prepared["embedding_text"],
                    max_limit=settings.max_input_tokens,
                )
                prepared["embedding_text"] = bounded_text
                prepared["token_count"] = token_count

                # Step 12: Sparse BM25 tokens extraction
                sparse_info = self.sparse_indexer.compute_sparse_vector(prepared["text"])
                bm25_tokens = sparse_info["term_frequencies"]

                # Step 7: Deterministic Point ID & Payload Generation
                point_id = self.point_gen.generate_point_id(
                    tenant_id=tenant_id,
                    document_id=doc_id,
                    document_version=doc_version,
                    chunk_id=prepared["chunk_id"],
                    index_version=index_version,
                )
                if len(sample_point_ids) < 5:
                    sample_point_ids.append(point_id)

                payload = self.point_gen.build_payload(
                    chunk_id=prepared["chunk_id"],
                    document_id=doc_id,
                    tenant_id=tenant_id,
                    document_version=doc_version,
                    index_version=index_version,
                    text=prepared["text"],
                    embedding_text=prepared["embedding_text"],
                    document_title=prepared.get("document_title"),
                    page_number=prepared.get("page_number", 1),
                    section=prepared.get("section"),
                    source_type=prepared.get("source_type", "pdf"),
                    token_count=token_count,
                    content_hash=prepared["content_hash"],
                    bm25_tokens=bm25_tokens,
                    is_active=True,
                    extra_metadata=prepared.get("metadata"),
                )

                prepared_records.append({
                    "point_id": point_id,
                    "embedding_text": prepared["embedding_text"],
                    "payload": payload,
                })

            # ---------------------------------------------------------
            # STEP 8: COLLECTION SCHEMA & PAYLOAD INDEX MANAGEMENT
            # ---------------------------------------------------------
            self.router.ensure_collection(
                collection_name=self.collection_name,
                dimension=self.dimension,
                distance="Cosine",
            )

            # ---------------------------------------------------------
            # STEP 5 & 9: BATCH EMBEDDING GENERATION & RELIABLE UPSERT
            # ---------------------------------------------------------
            self.job_repo.update_status(job_id, JobStatus.EMBEDDING)

            def progress_callback(processed: int, failed: int):
                self.job_repo.update_progress(job_id, processed, failed)

            batch_result = self.batch_processor.process_and_upsert_batches(
                collection_name=self.collection_name,
                prepared_chunks=prepared_records,
                on_progress_callback=progress_callback,
            )

            # ---------------------------------------------------------
            # STEP 10: INDEX VERIFICATION & RECONCILIATION
            # ---------------------------------------------------------
            self.job_repo.update_status(job_id, JobStatus.VERIFYING)
            verification = self.verifier.verify_index(
                collection_name=self.collection_name,
                tenant_id=tenant_id,
                document_id=doc_id,
                expected_points=len(prepared_records),
                sample_point_ids=sample_point_ids,
            )

            # ---------------------------------------------------------
            # STEP 11: INDEX LIFECYCLE & DOCUMENT VERSION MANAGEMENT
            # ---------------------------------------------------------
            if doc_version > 1:
                self.router.deactivate_previous_versions(
                    collection_name=self.collection_name,
                    tenant_id=tenant_id,
                    document_id=doc_id,
                    current_version=doc_version,
                )

            # Finalize Job & Metrics
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            self.job_repo.update_status(job_id, JobStatus.COMPLETED)

            quality_metrics = IndexingQualityMetrics(
                total_chunks_received=len(raw_chunks),
                dense_vectors_indexed=batch_result["upserted_count"],
                sparse_vectors_indexed=batch_result["upserted_count"],
                embedding_failures=batch_result["failed_count"],
                index_latency_ms=duration_ms,
                reconciliation_passed=verification["reconciliation_passed"],
                status="COMPLETED",
            )

            manifest = VectorIndexManifest(
                job_id=job_id,
                document_id=doc_id,
                tenant_id=tenant_id,
                document_version=doc_version,
                index_version=index_version,
                status="COMPLETED",
                contract_version="1.0.0",
                dense_collection=self.collection_name,
                sparse_collection=settings.sparse_collection_name,
                total_vectors_indexed=batch_result["upserted_count"],
                vector_dimension=self.dimension,
                model_name=self.model_name,
                indexing_quality=quality_metrics,
                processing_duration_ms=duration_ms,
                created_at=datetime.now(timezone.utc).isoformat(),
                active_version=True,
            )

            self.index_repo.save(manifest)
            logger.info("Successfully completed vector indexing for doc %s in %.2fms", doc_id, duration_ms)
            return manifest

        except Exception as e:
            logger.exception("Vector indexing job %s failed: %s", job_id, e)
            self.job_repo.update_status(job_id, JobStatus.FAILED, error_message=str(e))
            raise
