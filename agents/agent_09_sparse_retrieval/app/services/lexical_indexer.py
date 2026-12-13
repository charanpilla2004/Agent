"""Idempotent Incremental, Bulk & Atomic Versioned Lexical Indexing Pipeline for Agent 9."""
import hashlib
import time
from typing import Any, Dict, List, Optional
import uuid
from sqlalchemy.orm import Session

from agents.agent_09_sparse_retrieval.app.api.schemas.index_schema import (
    SparseBulkIndexRequest,
    SparseChunkInput,
    SparseIndexRequest,
    SparseIndexResponse,
)
from agents.agent_09_sparse_retrieval.app.core.config import settings
from agents.agent_09_sparse_retrieval.app.core.constants import SparseIndexingStatus
from agents.agent_09_sparse_retrieval.app.core.exceptions import SparseIndexingError
from agents.agent_09_sparse_retrieval.app.monitoring.metrics import metrics_recorder
from agents.agent_09_sparse_retrieval.app.nlp.entity_extractor import EntityExtractor
from agents.agent_09_sparse_retrieval.app.nlp.identifier_extractor import IdentifierExtractor
from agents.agent_09_sparse_retrieval.app.nlp.tokenizer import LexicalTokenizer
from database.models import (
    ChunkModel,
    DocumentMetadataRegistryModel,
    DocumentModel,
    SparseDocumentModel,
    SparseIndexJobModel,
)


def compute_chunk_content_hash(chunk: SparseChunkInput) -> str:
    if chunk.content_hash and chunk.content_hash.strip():
        return chunk.content_hash.strip()
    raw = "|".join([
        chunk.tenant_id,
        chunk.document_id,
        str(chunk.document_version),
        chunk.chunk_id,
        chunk.title,
        chunk.section_heading,
        chunk.body,
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class LexicalIndexerService:
    """Manages incremental/bulk BM25 indexing, idempotent hashes, atomic versions, deletions & DB sync."""

    @staticmethod
    def build_sparse_document_record(
        chunk: SparseChunkInput,
        *,
        index_name: str,
    ) -> SparseDocumentModel:
        c_hash = compute_chunk_content_hash(chunk)
        kw_text = " ".join(chunk.keywords or [])

        title_pos, title_len = LexicalTokenizer.build_inverted_positions(chunk.title or "")
        heading_pos, heading_len = LexicalTokenizer.build_inverted_positions(chunk.section_heading or "")
        kw_pos, kw_len = LexicalTokenizer.build_inverted_positions(kw_text)
        body_pos, body_len = LexicalTokenizer.build_inverted_positions(chunk.body or "")

        combined_raw = "\n".join([chunk.title or "", chunk.section_heading or "", kw_text, chunk.body or ""])
        extracted_ids = IdentifierExtractor.extract(combined_raw)
        exact_id_tokens = list(
            dict.fromkeys(
                [i.normalized for i in extracted_ids]
                + [i.original for i in extracted_ids]
            )
        )
        id_payload = [
            {
                "type": i.identifier_type,
                "original": i.original,
                "normalized": i.normalized,
                "parent_clause": i.parent_clause,
            }
            for i in extracted_ids
        ]

        entities = EntityExtractor.extract_all(combined_raw)
        ent_payload = [{"type": n.entity_type, "text": n.text, "canonical": n.canonical} for n in entities.names]
        amt_payload = [{"currency": a.currency, "amount": a.amount, "original": a.original} for a in entities.amounts]
        date_payload = [
            {"original": dt.original, "iso": dt.iso, "ambiguous": dt.ambiguous, "candidates": dt.candidate_isos}
            for dt in entities.dates
        ]

        pk = f"{index_name}:{chunk.tenant_id}:{chunk.document_id}:{chunk.document_version}:{chunk.chunk_id}"
        return SparseDocumentModel(
            id=pk,
            index_name=index_name,
            index_version=settings.SPARSE_INDEX_VERSION,
            analyzer_version=settings.SPARSE_ANALYZER_VERSION,
            tenant_id=chunk.tenant_id,
            document_id=chunk.document_id,
            document_version=chunk.document_version,
            parent_chunk_id=chunk.parent_chunk_id,
            chunk_id=chunk.chunk_id,
            knowledge_base_id=chunk.knowledge_base_id,
            domain=chunk.domain,
            subdomain=chunk.subdomain,
            document_type=chunk.document_type,
            department=chunk.department,
            language=chunk.language,
            document_status=chunk.document_status,
            is_active=chunk.is_active,
            sensitivity_level=chunk.sensitivity_level,
            allowed_roles=chunk.allowed_roles,
            allowed_group_ids=chunk.allowed_group_ids,
            effective_date=chunk.effective_date,
            page_number=chunk.page_number,
            chunk_type=chunk.chunk_type,
            content_hash=c_hash,
            title=chunk.title,
            section_heading=chunk.section_heading,
            keywords_text=kw_text,
            body=chunk.body,
            field_positions={
                "title": title_pos,
                "section_heading": heading_pos,
                "keywords": kw_pos,
                "body": body_pos,
            },
            field_lengths={
                "title": title_len,
                "section_heading": heading_len,
                "keywords": kw_len,
                "body": body_len,
            },
            identifiers=id_payload,
            exact_identifier_tokens=exact_id_tokens,
            entities=ent_payload,
            amounts=amt_payload,
            dates=date_payload,
            custom_metadata=chunk.custom_metadata,
        )

    @classmethod
    def index_document(
        cls,
        db: Session,
        request: SparseIndexRequest,
        *,
        on_cache_invalidate: Optional[Any] = None,
    ) -> SparseIndexResponse:
        start = time.perf_counter()
        target_index = (request.index_name or settings.SPARSE_INDEX_NAME).strip()
        job_id = f"sidx_{uuid.uuid4().hex[:12]}"

        job = SparseIndexJobModel(
            job_id=job_id,
            tenant_id=request.tenant_id,
            document_id=request.document_id,
            document_version=request.document_version,
            index_name=target_index,
            index_version=settings.SPARSE_INDEX_VERSION,
            status=SparseIndexingStatus.QUEUED.value,
            total_chunks=len(request.chunks),
            indexed_chunks=0,
            failed_chunks=0,
        )
        db.add(job)
        db.commit()

        indexed = 0
        skipped = 0
        failed = 0
        errors: List[str] = []
        dead_letters: List[Dict[str, Any]] = []

        try:
            job.status = SparseIndexingStatus.PROCESSING.value
            db.commit()

            # Check existing hashes for idempotency
            existing_rows = (
                db.query(SparseDocumentModel)
                .filter(
                    SparseDocumentModel.index_name == target_index,
                    SparseDocumentModel.tenant_id == request.tenant_id,
                    SparseDocumentModel.document_id == request.document_id,
                    SparseDocumentModel.document_version == request.document_version,
                )
                .all()
            )
            existing_by_pk = {r.id: r for r in existing_rows}

            new_models: List[SparseDocumentModel] = []
            for chunk in request.chunks:
                if chunk.tenant_id != request.tenant_id or chunk.document_id != request.document_id:
                    failed += 1
                    errors.append(f"Chunk '{chunk.chunk_id}' tenant/document mismatch.")
                    dead_letters.append({"chunk_id": chunk.chunk_id, "reason": "tenant_doc_mismatch"})
                    continue

                c_hash = compute_chunk_content_hash(chunk)
                pk = f"{target_index}:{chunk.tenant_id}:{chunk.document_id}:{request.document_version}:{chunk.chunk_id}"
                existing = existing_by_pk.get(pk)
                if existing is not None and existing.content_hash == c_hash and existing.is_active:
                    skipped += 1
                    continue

                synced_chunk = chunk.model_copy(update={"document_version": request.document_version})
                rec = cls.build_sparse_document_record(synced_chunk, index_name=target_index)
                new_models.append(rec)

            job.status = SparseIndexingStatus.VALIDATING.value
            db.commit()

            # Atomic transaction: insert/update chunks and deactivate previous versions cleanly
            if request.deactivate_previous_versions and not dead_letters:
                db.query(SparseDocumentModel).filter(
                    SparseDocumentModel.index_name == target_index,
                    SparseDocumentModel.tenant_id == request.tenant_id,
                    SparseDocumentModel.document_id == request.document_id,
                    SparseDocumentModel.document_version < request.document_version,
                ).update({"is_active": False, "document_status": "INACTIVE"}, synchronize_session=False)

            for m in new_models:
                db.merge(m)
                indexed += 1

            job.indexed_chunks = indexed + skipped
            job.failed_chunks = failed
            job.dead_letter_payload = dead_letters or None
            job.status = SparseIndexingStatus.FAILED.value if dead_letters else SparseIndexingStatus.INDEXED.value
            if errors:
                job.error_message = "; ".join(errors)
            db.commit()

            if on_cache_invalidate is not None:
                on_cache_invalidate(request.tenant_id)

            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            metrics_recorder.record_indexing(
                tenant_id=request.tenant_id,
                status=job.status,
                latency_ms=latency_ms,
                chunks_count=indexed,
                failed=failed > 0,
            )

            return SparseIndexResponse(
                job_id=job_id,
                tenant_id=request.tenant_id,
                document_id=request.document_id,
                document_version=request.document_version,
                index_name=target_index,
                index_version=settings.SPARSE_INDEX_VERSION,
                status=SparseIndexingStatus(job.status),
                total_chunks=len(request.chunks),
                indexed_chunks=indexed,
                skipped_idempotent_chunks=skipped,
                failed_chunks=failed,
                errors=errors,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            db.rollback()
            job.status = SparseIndexingStatus.FAILED.value
            job.error_message = str(exc)
            db.add(job)
            db.commit()
            metrics_recorder.record_indexing(
                tenant_id=request.tenant_id,
                status=SparseIndexingStatus.FAILED.value,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                chunks_count=0,
                failed=True,
            )
            raise SparseIndexingError(f"Lexical indexing failed: {exc}") from exc

    @classmethod
    def bulk_index_documents(
        cls,
        db: Session,
        request: SparseBulkIndexRequest,
        *,
        on_cache_invalidate: Optional[Any] = None,
    ) -> List[SparseIndexResponse]:
        responses: List[SparseIndexResponse] = []
        batch_sz = request.batch_size or settings.BULK_INDEX_BATCH_SIZE
        for doc_req in request.documents:
            # Slice huge chunk lists by configured batch size while tracking atomic document version
            chunks = doc_req.chunks
            if len(chunks) <= batch_sz:
                eff = doc_req.model_copy(
                    update={"tenant_id": request.tenant_id, "index_name": doc_req.index_name or request.index_name}
                )
                responses.append(cls.index_document(db, eff, on_cache_invalidate=on_cache_invalidate))
            else:
                for i in range(0, len(chunks), batch_sz):
                    sub = doc_req.model_copy(
                        update={
                            "tenant_id": request.tenant_id,
                            "index_name": doc_req.index_name or request.index_name,
                            "deactivate_previous_versions": (i == 0 and doc_req.deactivate_previous_versions),
                            "chunks": chunks[i : i + batch_sz],
                        }
                    )
                    responses.append(cls.index_document(db, sub, on_cache_invalidate=on_cache_invalidate))
        return responses

    @staticmethod
    def delete_document(
        db: Session,
        *,
        tenant_id: str,
        document_id: str,
        index_name: Optional[str] = None,
        on_cache_invalidate: Optional[Any] = None,
    ) -> int:
        target_index = (index_name or settings.SPARSE_INDEX_NAME).strip()
        deleted_count = (
            db.query(SparseDocumentModel)
            .filter(
                SparseDocumentModel.index_name == target_index,
                SparseDocumentModel.tenant_id == tenant_id,
                SparseDocumentModel.document_id == document_id,
            )
            .delete(synchronize_session=False)
        )
        db.commit()
        if on_cache_invalidate is not None:
            on_cache_invalidate(tenant_id)
        return int(deleted_count)

    @classmethod
    def sync_tenant_from_chunks_db(
        cls,
        db: Session,
        *,
        tenant_id: str,
        index_name: Optional[str] = None,
    ) -> int:
        """Lazily indexes existing active Agent 03/04 ChunkModel rows for `tenant_id` if missing from sparse index."""
        target_index = (index_name or settings.SPARSE_INDEX_NAME).strip()
        chunks = db.query(ChunkModel).filter(ChunkModel.tenant_id == tenant_id).all()
        if not chunks:
            return 0

        existing_ids = {
            r[0]
            for r in db.query(SparseDocumentModel.chunk_id)
            .filter(
                SparseDocumentModel.index_name == target_index,
                SparseDocumentModel.tenant_id == tenant_id,
            )
            .all()
        }
        missing = [c for c in chunks if c.id not in existing_ids]
        if not missing:
            return 0

        doc_ids = list({c.document_id for c in missing})
        docs_map = {
            d.id: d
            for d in db.query(DocumentModel)
            .filter(DocumentModel.tenant_id == tenant_id, DocumentModel.id.in_(doc_ids))
            .all()
        }
        regs_map = {
            r.document_id: r
            for r in db.query(DocumentMetadataRegistryModel)
            .filter(DocumentMetadataRegistryModel.tenant_id == tenant_id, DocumentMetadataRegistryModel.document_id.in_(doc_ids))
            .all()
        }

        synced = 0
        for ch in missing:
            doc = docs_map.get(ch.document_id)
            reg = regs_map.get(ch.document_id)
            if doc is not None and str(doc.status).lower() in {"deleted", "failed"}:
                continue
            if reg is not None and (not reg.is_active or str(reg.processing_status).upper() == "DELETED"):
                continue

            doc_title = getattr(reg, "title", None) or getattr(reg, "file_name", None) or (doc.file_name if doc else "")
            c_in = SparseChunkInput(
                chunk_id=ch.id,
                document_id=ch.document_id,
                tenant_id=tenant_id,
                parent_chunk_id=ch.parent_chunk_id,
                document_version=int(getattr(reg, "version", None) or (doc.version if doc else 1) or 1),
                knowledge_base_id=getattr(reg, "knowledge_base_id", None),
                domain=str(getattr(reg, "domain", None) or "GENERAL"),
                subdomain=getattr(reg, "subdomain", None),
                document_type=str(getattr(reg, "document_type", None) or "GENERAL"),
                sensitivity_level=str(getattr(reg, "sensitivity_level", None) or "public"),
                allowed_roles=list(getattr(reg, "allowed_roles", None) or []),
                allowed_group_ids=list(getattr(reg, "allowed_group_ids", None) or []),
                page_number=int(ch.page_number or 1),
                chunk_type=str(ch.chunk_type or "child"),
                title=doc_title or "",
                section_heading=ch.section_path or "",
                body=ch.content or "",
                content_hash=ch.content_hash,
            )
            db.merge(cls.build_sparse_document_record(c_in, index_name=target_index))
            synced += 1

        if synced:
            db.commit()
        return synced

    @staticmethod
    def get_index_status(db: Session, *, tenant_id: Optional[str] = None, index_name: Optional[str] = None) -> Dict[str, Any]:
        target_index = (index_name or settings.SPARSE_INDEX_NAME).strip()
        q = db.query(SparseDocumentModel).filter(SparseDocumentModel.index_name == target_index)
        if tenant_id:
            q = q.filter(SparseDocumentModel.tenant_id == tenant_id)
        total_chunks = q.count()
        active_chunks = q.filter(SparseDocumentModel.is_active.is_(True)).count()

        jq = db.query(SparseIndexJobModel).filter(SparseIndexJobModel.index_name == target_index)
        if tenant_id:
            jq = jq.filter(SparseIndexJobModel.tenant_id == tenant_id)
        jobs = jq.order_by(SparseIndexJobModel.created_at.desc()).limit(10).all()

        return {
            "index_name": target_index,
            "index_version": settings.SPARSE_INDEX_VERSION,
            "analyzer_version": settings.SPARSE_ANALYZER_VERSION,
            "backend": settings.SPARSE_BACKEND,
            "total_indexed_chunks": total_chunks,
            "active_chunks": active_chunks,
            "recent_jobs": [
                {
                    "job_id": j.job_id,
                    "document_id": j.document_id,
                    "version": j.document_version,
                    "status": j.status,
                    "indexed_chunks": j.indexed_chunks,
                    "failed_chunks": j.failed_chunks,
                }
                for j in jobs
            ],
        }
