"""Task 3: Batched Citation Registry, Provenance, Hash & Lifecycle Validator (Zero Redirects)."""
import hashlib
import re
from typing import Dict, List, Optional, Set, Tuple
from sqlalchemy.orm import Session

from database.models import ChunkModel, DocumentMetadataRegistryModel, DocumentModel
from agents.agent_15_claim_verification.app.api.schemas.claim import CitationValidationResultItem
from agents.agent_15_claim_verification.app.api.schemas.request import (
    CitationRefInput,
    EvidenceChunkInput,
)
from agents.agent_15_claim_verification.app.models.enums import CitationValidationStatus

_CIT_FORMAT_RE = re.compile(r"^[A-Za-z0-9_.:-]{2,64}$")


class CitationValidator:
    """Validates citation existence, DB provenance, tenant/KB scope, version, revocation & hash integrity in batches."""

    @staticmethod
    def validate_batch(
        *,
        tenant_id: str,
        authorized_kb_ids: List[str],
        citation_refs: List[CitationRefInput],
        all_attached_tags: List[str],
        evidence_by_chunk: Dict[str, EvidenceChunkInput],
        document_metadata_map: Optional[Dict[str, Dict]] = None,
        db_session: Optional[Session] = None,
    ) -> Tuple[List[CitationValidationResultItem], Dict[str, CitationValidationStatus]]:
        allowed_kbs: Set[str] = {k.strip() for k in authorized_kb_ids if k and k.strip()}
        cit_map: Dict[str, CitationRefInput] = {c.citation_id: c for c in citation_refs}
        doc_meta_map = document_metadata_map or {}

        # Merge declared citation_refs + any inline citation tags referenced by claims
        items_to_check: List[Tuple[str, str, Optional[CitationRefInput]]] = []
        seen_pairs: Set[Tuple[str, str]] = set()
        for c in citation_refs:
            pair = (c.citation_id, c.chunk_id)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                items_to_check.append((c.citation_id, c.chunk_id, c))

        for tag in all_attached_tags:
            if tag in cit_map:
                continue
            pair = (tag, tag)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                items_to_check.append((tag, tag, None))

        # Batched DB lookups (avoid 1 query per claim/citation!)
        chunk_ids = [cid for _, cid, _ in items_to_check if cid]
        db_chunks: Dict[str, ChunkModel] = {}
        db_docs: Dict[str, DocumentModel] = {}
        db_regs: Dict[str, DocumentMetadataRegistryModel] = {}

        if db_session is not None and chunk_ids:
            c_rows = db_session.query(ChunkModel).filter(ChunkModel.id.in_(chunk_ids)).all()
            db_chunks = {r.id: r for r in c_rows}
            d_ids = list({r.document_id for r in c_rows} | {ev.document_id for ev in evidence_by_chunk.values()})
            if d_ids:
                d_rows = db_session.query(DocumentModel).filter(DocumentModel.id.in_(d_ids)).all()
                db_docs = {d.id: d for d in d_rows}
                reg_rows = db_session.query(DocumentMetadataRegistryModel).filter(DocumentMetadataRegistryModel.document_id.in_(d_ids)).all()
                db_regs = {rr.document_id: rr for rr in reg_rows}

        results: List[CitationValidationResultItem] = []
        status_by_ref: Dict[str, CitationValidationStatus] = {}

        for cit_id, chunk_id, ref_obj in items_to_check:
            if not _CIT_FORMAT_RE.match(cit_id) or not _CIT_FORMAT_RE.match(chunk_id):
                st = CitationValidationStatus.INVALID_CITATION
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, status=st, is_valid=False, details="Malformed citation or chunk ID format."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            ev = evidence_by_chunk.get(chunk_id)
            dbc = db_chunks.get(chunk_id)

            if ev is None and dbc is None:
                st = CitationValidationStatus.BROKEN_REFERENCE if ref_obj else CitationValidationStatus.INVALID_CITATION
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, status=st, is_valid=False, details="Referenced chunk does not exist in approved evidence or tenant registry."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            # Tenant ownership check (fail-closed; never redirect!)
            actual_tenant = ev.tenant_id if ev is not None else (dbc.tenant_id if dbc is not None else "")
            if actual_tenant.strip() != tenant_id.strip():
                st = CitationValidationStatus.TENANT_MISMATCH
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, status=st, is_valid=False, details="Citation targets evidence belonging to another tenant."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            # KB authorization check
            kb_id = ev.knowledge_base_id if ev else None
            doc_id = ev.document_id if ev is not None else (dbc.document_id if dbc is not None else None)
            if doc_id and doc_id in db_regs and db_regs[doc_id].knowledge_base_id:
                kb_id = kb_id or db_regs[doc_id].knowledge_base_id
            if allowed_kbs and kb_id and kb_id not in allowed_kbs:
                st = CitationValidationStatus.SOURCE_UNAVAILABLE
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, document_id=doc_id, status=st, is_valid=False, details="Citation source outside authorized knowledge base."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            # Document existence, revocation & lifecycle check
            db_doc = db_docs.get(doc_id) if doc_id else None
            if ev is not None and (bool(ev.is_revoked) or (ev.document_status or "").lower() in ("revoked", "deleted")):
                st = CitationValidationStatus.REVOKED_SOURCE
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, document_id=doc_id, status=st, is_valid=False, details="Cited source document is revoked or deleted."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue
            if db_doc is not None and str(getattr(db_doc, "status", "")).lower() in ("revoked", "deleted", "failed"):
                st = CitationValidationStatus.REVOKED_SOURCE
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, document_id=doc_id, status=st, is_valid=False, details="Cited document revoked in database."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            # Version mismatch check
            ev_ver = ev.document_version if ev is not None else None
            ref_ver = ref_obj.document_version if ref_obj is not None else None
            reg_ver = db_doc.version if db_doc is not None else (doc_meta_map.get(doc_id or "", {}).get("latest_version") if doc_id else None)
            if (ref_ver is not None and ev_ver is not None and int(ref_ver) != int(ev_ver)) or (
                ev_ver is not None and reg_ver is not None and int(ev_ver) != int(reg_ver)
            ):
                st = CitationValidationStatus.VERSION_MISMATCH
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, document_id=doc_id, status=st, is_valid=False, details="Cited document version mismatches active registry version."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            # Outdated / Superseded check
            if ev is not None and (ev.superseded_by or (ev.document_status or "").lower() == "superseded"):
                st = CitationValidationStatus.OUTDATED_SOURCE
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, document_id=doc_id, status=st, is_valid=False, details="Cited document has been superseded."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            # Page / location integrity check
            if ref_obj and ref_obj.page_number is not None and ev and ev.page_number is not None and ref_obj.page_number != ev.page_number:
                st = CitationValidationStatus.LOCATION_MISMATCH
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, document_id=doc_id, status=st, is_valid=False, details=f"Page mismatch: citation={ref_obj.page_number}, evidence={ev.page_number}."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            # Content hash integrity check if supplied alongside evidence text
            if ev and ev.content_hash and dbc is not None and dbc.content_hash and ev.content_hash != dbc.content_hash:
                st = CitationValidationStatus.LOCATION_MISMATCH
                results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, document_id=doc_id, status=st, is_valid=False, details="Evidence content hash changed since indexing."))
                status_by_ref[cit_id] = status_by_ref[chunk_id] = st
                continue

            st = CitationValidationStatus.VALID
            results.append(CitationValidationResultItem(citation_id=cit_id, chunk_id=chunk_id, document_id=doc_id, status=st, is_valid=True, details="Registry, tenant, version, and hash checks passed."))
            status_by_ref[cit_id] = status_by_ref[chunk_id] = st

        return results, status_by_ref
