"""Module 8 Client: Document Metadata Registry synchronized with Agents 1-4 & Domain Events."""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import httpx
from sqlalchemy import and_, select
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.config.settings import settings
from database.connection import SyncSessionLocal
from database.models import DocumentMetadataRegistryModel, DocumentModel, IndexJobModel
from shared.events.event_bus import DomainEvent, EventBus


class MetadataRegistryClient:
    """Queries and synchronizes the Document Metadata Registry without calling Agents 1-4."""

    def __init__(self, db_session: Optional[Session] = None):
        self.db_session = db_session

    def list_tenant_records(self, tenant_id: str) -> List[Dict[str, Any]]:
        """Fetches active & non-active metadata records strictly scoped to tenant_id."""
        if settings.METADATA_REGISTRY_URL:
            try:
                resp = httpx.get(
                    f"{settings.METADATA_REGISTRY_URL.rstrip('/')}/tenants/{tenant_id}/documents",
                    timeout=settings.METADATA_REGISTRY_TIMEOUT,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        return data
            except Exception:
                pass

        own_session = self.db_session is None
        db = self.db_session or SyncSessionLocal()
        try:
            reg_rows = db.scalars(
                select(DocumentMetadataRegistryModel).where(
                    DocumentMetadataRegistryModel.tenant_id == tenant_id
                )
            ).all()

            records: Dict[str, Dict[str, Any]] = {}
            for r in reg_rows:
                records[r.document_id] = {
                    "document_id": r.document_id,
                    "tenant_id": r.tenant_id,
                    "knowledge_base_id": r.knowledge_base_id,
                    "domain": (r.domain or "GENERAL").upper(),
                    "subdomain": (r.subdomain or "OVERVIEW").upper(),
                    "document_type": (r.document_type or "GENERAL").upper(),
                    "processing_status": (r.processing_status or "INDEXED").upper(),
                    "vector_collection": r.vector_collection or settings.COLLECTION_NAME,
                    "version": int(r.version or 1),
                    "is_active": bool(r.is_active),
                    "sensitivity_level": (r.sensitivity_level or "public").lower(),
                    "allowed_roles": list(r.allowed_roles or []),
                    "allowed_group_ids": list(r.allowed_group_ids or []),
                    "title": r.title or r.file_name or "",
                    "file_name": r.file_name or "",
                    "chunk_count": int(r.chunk_count or 0),
                }

            # Hydrate any existing DocumentModel / IndexJobModel rows not yet mirrored in registry
            docs = db.scalars(
                select(DocumentModel).where(DocumentModel.tenant_id == tenant_id)
            ).all()
            if docs:
                jobs = db.scalars(
                    select(IndexJobModel)
                    .where(IndexJobModel.tenant_id == tenant_id)
                    .order_by(IndexJobModel.updated_at.desc())
                ).all()
                latest_job_by_doc: Dict[str, IndexJobModel] = {}
                for j in jobs:
                    if j.document_id not in latest_job_by_doc:
                        latest_job_by_doc[j.document_id] = j

                for d in docs:
                    if d.id in records:
                        continue
                    cmeta = d.custom_metadata if isinstance(d.custom_metadata, dict) else {}
                    dom = str(cmeta.get("domain") or "GENERAL").upper()
                    sub = str(cmeta.get("subdomain") or "OVERVIEW").upper()
                    dtype = str(cmeta.get("document_type") or "GENERAL").upper()
                    job = latest_job_by_doc.get(d.id)
                    raw_status = str(d.status or "").lower()
                    is_indexed = raw_status in {"indexed", "completed", "ready"} or (
                        job is not None and str(job.status).upper() == "COMPLETED"
                    )
                    proc_status = "INDEXED" if is_indexed else (
                        "FAILED" if raw_status in {"failed", "error"} else "PROCESSING"
                    )
                    records[d.id] = {
                        "document_id": d.id,
                        "tenant_id": d.tenant_id,
                        "knowledge_base_id": str(cmeta.get("knowledge_base_id") or f"KB-{dom}-001"),
                        "domain": dom,
                        "subdomain": sub,
                        "document_type": dtype,
                        "processing_status": proc_status,
                        "vector_collection": (job.collection_name if job else None) or settings.COLLECTION_NAME,
                        "version": int(d.version or 1),
                        "is_active": proc_status == "INDEXED",
                        "sensitivity_level": str(cmeta.get("sensitivity_level") or "public").lower(),
                        "allowed_roles": list(cmeta.get("allowed_roles") or []),
                        "allowed_group_ids": list(cmeta.get("allowed_group_ids") or []),
                        "title": str(cmeta.get("title") or d.file_name),
                        "file_name": d.file_name,
                        "chunk_count": int(job.processed_chunks if job else 0),
                    }

            return list(records.values())
        finally:
            if own_session:
                db.close()

    def upsert_registry_entry(self, entry: Dict[str, Any]) -> None:
        """Upserts a document metadata registry record on Agent 4 lifecycle events."""
        own_session = self.db_session is None
        db = self.db_session or SyncSessionLocal()
        try:
            doc_id = str(entry["document_id"])
            row = db.get(DocumentMetadataRegistryModel, doc_id)
            dom = str(entry.get("domain") or "GENERAL").upper()
            if row is None:
                row = DocumentMetadataRegistryModel(
                    document_id=doc_id,
                    tenant_id=str(entry["tenant_id"]),
                    knowledge_base_id=str(entry.get("knowledge_base_id") or f"KB-{dom}-001"),
                    domain=dom,
                    subdomain=str(entry.get("subdomain") or "OVERVIEW").upper(),
                    document_type=str(entry.get("document_type") or "GENERAL").upper(),
                    processing_status=str(entry.get("processing_status") or "INDEXED").upper(),
                    vector_collection=str(entry.get("vector_collection") or settings.COLLECTION_NAME),
                    version=int(entry.get("version") or 1),
                    is_active=bool(entry.get("is_active", True)),
                    sensitivity_level=str(entry.get("sensitivity_level") or "public").lower(),
                    allowed_roles=list(entry.get("allowed_roles") or []),
                    allowed_group_ids=list(entry.get("allowed_group_ids") or []),
                    title=entry.get("title") or entry.get("file_name"),
                    file_name=entry.get("file_name"),
                    chunk_count=int(entry.get("chunk_count") or 0),
                    custom_metadata=dict(entry.get("custom_metadata") or {}),
                )
                db.add(row)
            else:
                row.knowledge_base_id = str(entry.get("knowledge_base_id") or row.knowledge_base_id)
                row.domain = dom
                row.subdomain = str(entry.get("subdomain") or row.subdomain).upper()
                row.document_type = str(entry.get("document_type") or row.document_type).upper()
                row.processing_status = str(entry.get("processing_status") or row.processing_status).upper()
                row.vector_collection = str(entry.get("vector_collection") or row.vector_collection)
                row.version = int(entry.get("version") or row.version)
                row.is_active = bool(entry.get("is_active", row.is_active))
                if "sensitivity_level" in entry:
                    row.sensitivity_level = str(entry["sensitivity_level"]).lower()
                if "allowed_roles" in entry:
                    row.allowed_roles = list(entry["allowed_roles"] or [])
                if "allowed_group_ids" in entry:
                    row.allowed_group_ids = list(entry["allowed_group_ids"] or [])
                row.chunk_count = int(entry.get("chunk_count") or row.chunk_count)
                row.updated_at = datetime.now(timezone.utc)
            db.commit()
        finally:
            if own_session:
                db.close()

    def handle_domain_event(self, event: DomainEvent) -> None:
        """Handles DOCUMENT_INDEXED / UPDATED / DELETED / PROCESSING_FAILED events."""
        etype = event.event_type.upper()
        payload = dict(event.payload or {})
        payload.setdefault("document_id", event.aggregate_id)
        payload.setdefault("tenant_id", event.tenant_id)

        if etype in {"DOCUMENT_INDEXED", "DOCUMENT.INDEXED"}:
            payload["processing_status"] = "INDEXED"
            payload["is_active"] = True
            self.upsert_registry_entry(payload)
        elif etype in {"DOCUMENT_UPDATED", "DOCUMENT.UPDATED"}:
            payload.setdefault("processing_status", "INDEXED")
            payload["is_active"] = True
            self.upsert_registry_entry(payload)
        elif etype in {"DOCUMENT_DELETED", "DOCUMENT.DELETED"}:
            own_session = self.db_session is None
            db = self.db_session or SyncSessionLocal()
            try:
                row = db.scalar(
                    select(DocumentMetadataRegistryModel).where(
                        and_(
                            DocumentMetadataRegistryModel.document_id == str(event.aggregate_id),
                            DocumentMetadataRegistryModel.tenant_id == event.tenant_id,
                        )
                    )
                )
                if row:
                    row.processing_status = "DELETED"
                    row.is_active = False
                    row.updated_at = datetime.now(timezone.utc)
                    db.commit()
            finally:
                if own_session:
                    db.close()
        elif etype in {"DOCUMENT_PROCESSING_FAILED", "DOCUMENT.PROCESSING_FAILED"}:
            payload["processing_status"] = "FAILED"
            payload["is_active"] = False
            self.upsert_registry_entry(payload)


def register_registry_event_handlers(event_bus: EventBus, client: Optional[MetadataRegistryClient] = None) -> None:
    """Subscribes the MetadataRegistryClient to Admin document lifecycle events."""
    reg = client or MetadataRegistryClient()
    for ev_name in (
        "DOCUMENT_INDEXED",
        "DOCUMENT_UPDATED",
        "DOCUMENT_DELETED",
        "DOCUMENT_PROCESSING_FAILED",
    ):
        event_bus.subscribe(ev_name, reg.handle_domain_event)
