"""KB, Document Lifecycle, ACL & Prompt-Injection Security Validator."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Set
from sqlalchemy.orm import Session

from database.models import DocumentMetadataRegistryModel, DocumentModel
from agents.agent_15_claim_verification.app.api.schemas.request import EvidenceChunkInput
from agents.agent_15_claim_verification.app.utils.text_utils import has_prompt_injection


@dataclass
class EvidenceSecurityOutcome:
    authorized: List[EvidenceChunkInput]
    cross_tenant_chunk_ids: List[str]
    unauthorized_kb_chunk_ids: List[str]
    revoked_or_deleted_ids: List[str]
    acl_denied_ids: List[str]
    injection_flagged_ids: List[str]


class AccessValidator:
    """Validates tenant ownership, KB scope, active lifecycle & RBAC without touching unauthorized tenants."""

    @staticmethod
    def filter_and_audit(
        *,
        tenant_id: str,
        authorized_kb_ids: List[str],
        user_roles: List[str],
        evidence: List[EvidenceChunkInput],
        db_session: Optional[Session] = None,
    ) -> EvidenceSecurityOutcome:
        allowed_kbs: Set[str] = {k.strip() for k in authorized_kb_ids if k and k.strip()}
        roles_lower = {r.strip().lower() for r in user_roles if r and r.strip()}
        is_super = "super_admin" in roles_lower

        doc_ids = list({e.document_id for e in evidence if e.tenant_id.strip() == tenant_id.strip()})
        doc_map: Dict[str, DocumentModel] = {}
        reg_map: Dict[str, DocumentMetadataRegistryModel] = {}
        if db_session is not None and doc_ids:
            docs = (
                db_session.query(DocumentModel)
                .filter(DocumentModel.tenant_id == tenant_id, DocumentModel.id.in_(doc_ids))
                .all()
            )
            doc_map = {d.id: d for d in docs}
            regs = (
                db_session.query(DocumentMetadataRegistryModel)
                .filter(DocumentMetadataRegistryModel.tenant_id == tenant_id, DocumentMetadataRegistryModel.document_id.in_(doc_ids))
                .all()
            )
            reg_map = {r.document_id: r for r in regs}

        authorized: List[EvidenceChunkInput] = []
        cross_tenant: List[str] = []
        unauth_kb: List[str] = []
        revoked: List[str] = []
        acl_denied: List[str] = []
        inj_flagged: List[str] = []

        for ev in evidence:
            if ev.tenant_id.strip() != tenant_id.strip():
                cross_tenant.append(ev.chunk_id)
                continue
            if allowed_kbs and ev.knowledge_base_id and ev.knowledge_base_id.strip() not in allowed_kbs:
                unauth_kb.append(ev.chunk_id)
                continue
            if bool(ev.is_revoked) or (ev.document_status or "").lower() in ("revoked", "deleted"):
                revoked.append(ev.chunk_id)
                continue

            drow = doc_map.get(ev.document_id)
            if drow is not None and str(getattr(drow, "status", "")).lower() in ("revoked", "deleted", "failed"):
                revoked.append(ev.chunk_id)
                continue

            rrow = reg_map.get(ev.document_id)
            if rrow is not None:
                if not bool(rrow.is_active):
                    revoked.append(ev.chunk_id)
                    continue
                if allowed_kbs and rrow.knowledge_base_id and rrow.knowledge_base_id not in allowed_kbs:
                    unauth_kb.append(ev.chunk_id)
                    continue
                if not is_super and rrow.allowed_roles:
                    doc_roles = {str(r).lower() for r in rrow.allowed_roles if r}
                    if roles_lower and not (doc_roles & roles_lower):
                        acl_denied.append(ev.chunk_id)
                        continue

            if has_prompt_injection(ev.text):
                inj_flagged.append(ev.chunk_id)

            authorized.append(ev)

        return EvidenceSecurityOutcome(
            authorized=authorized,
            cross_tenant_chunk_ids=cross_tenant,
            unauthorized_kb_chunk_ids=unauth_kb,
            revoked_or_deleted_ids=revoked,
            acl_denied_ids=acl_denied,
            injection_flagged_ids=inj_flagged,
        )
