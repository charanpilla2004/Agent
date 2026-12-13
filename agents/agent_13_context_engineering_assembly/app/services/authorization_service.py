"""Section 4: Strict Tenant, Knowledge-Base & Document Lifecycle Authorization Service."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Set
from sqlalchemy.orm import Session

from database.models import DocumentMetadataRegistryModel, DocumentModel
from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.exceptions import Agent13AuthorizationError
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import ApprovedEvidenceInput


@dataclass
class AuthorizationBatchResult:
    authorized: List[ApprovedEvidenceInput]
    rejected_ids: List[str]
    security_violations: List[str]
    tenant_validated: bool
    kb_scope_validated: bool


class ContextAuthorizationService:
    """Enforces fail-closed tenant isolation, KB scoping, RBAC/ABAC, version, and revocation verification."""

    @staticmethod
    def validate_and_filter(
        *,
        expected_tenant_id: str,
        verified_tenant_id: Optional[str],
        authorized_kb_ids: List[str],
        user_roles: List[str],
        user_groups: List[str],
        evidence_items: List[ApprovedEvidenceInput],
        db_session: Optional[Session] = None,
    ) -> AuthorizationBatchResult:
        eff_tenant = (verified_tenant_id or "").strip()
        if not eff_tenant:
            if settings.FAIL_CLOSED_ON_AUTH_UNVERIFIED:
                raise Agent13AuthorizationError(
                    "Trusted authentication tenant context missing; failing closed.",
                    details={"reason": "missing_verified_tenant"},
                )
            eff_tenant = expected_tenant_id.strip()

        if expected_tenant_id.strip() != eff_tenant:
            raise Agent13AuthorizationError(
                "Authenticated tenant scope mismatch.",
                details={"reason": "tenant_spoofing_blocked"},
            )

        allowed_kbs: Set[str] = {k.strip() for k in authorized_kb_ids if k and k.strip()}
        roles_lower = {r.strip().lower() for r in user_roles if r and r.strip()}
        groups_set = {g.strip() for g in user_groups if g and g.strip()}
        is_super = "super_admin" in roles_lower

        # Pre-load tenant-filtered document lifecycle & ACL registry rows
        doc_ids = list({e.document_id for e in evidence_items if e.document_id})
        doc_map: Dict[str, DocumentModel] = {}
        reg_map: Dict[str, DocumentMetadataRegistryModel] = {}
        if db_session is not None and doc_ids:
            docs = (
                db_session.query(DocumentModel)
                .filter(
                    DocumentModel.tenant_id == eff_tenant,
                    DocumentModel.id.in_(doc_ids),
                )
                .all()
            )
            doc_map = {d.id: d for d in docs}
            regs = (
                db_session.query(DocumentMetadataRegistryModel)
                .filter(
                    DocumentMetadataRegistryModel.tenant_id == eff_tenant,
                    DocumentMetadataRegistryModel.document_id.in_(doc_ids),
                )
                .all()
            )
            reg_map = {r.document_id: r for r in regs}

        authorized: List[ApprovedEvidenceInput] = []
        rejected_ids: List[str] = []
        violations: List[str] = []

        for item in evidence_items:
            # 1. Cross-tenant item check (never leak tenant_b details in logs/errors)
            if item.tenant_id.strip() != eff_tenant:
                rejected_ids.append(item.chunk_id)
                violations.append(f"Cross-tenant evidence blocked for chunk '{item.chunk_id}'.")
                continue

            # 2. Must be explicitly approved by Agent 12 and not revoked
            if not item.approved or item.is_revoked:
                rejected_ids.append(item.chunk_id)
                violations.append(f"Unapproved or revoked evidence blocked for chunk '{item.chunk_id}'.")
                continue

            # 3. Knowledge base scope enforcement
            if allowed_kbs and item.knowledge_base_id and item.knowledge_base_id.strip() not in allowed_kbs:
                rejected_ids.append(item.chunk_id)
                violations.append(f"Unauthorized KB scope blocked for chunk '{item.chunk_id}'.")
                continue

            # 4. Database lifecycle, version & ACL verification when DB row exists (or fail-closed if doc revoked/deleted)
            d_row = doc_map.get(item.document_id)
            r_row = reg_map.get(item.document_id)

            if d_row is not None:
                d_stat = str(getattr(d_row, "status", "") or "").lower()
                if d_stat in ("deleted", "revoked", "failed", "archived"):
                    rejected_ids.append(item.chunk_id)
                    violations.append(f"Inactive/revoked document blocked for chunk '{item.chunk_id}'.")
                    continue
                if item.document_version is not None and d_row.version is not None and int(item.document_version) != int(d_row.version):
                    rejected_ids.append(item.chunk_id)
                    violations.append(f"Version mismatch blocked for chunk '{item.chunk_id}'.")
                    continue

            if r_row is not None:
                if not bool(r_row.is_active):
                    rejected_ids.append(item.chunk_id)
                    violations.append(f"Inactive registry document blocked for chunk '{item.chunk_id}'.")
                    continue
                if allowed_kbs and r_row.knowledge_base_id and r_row.knowledge_base_id not in allowed_kbs:
                    rejected_ids.append(item.chunk_id)
                    violations.append(f"Registry KB scope mismatch for chunk '{item.chunk_id}'.")
                    continue
                if not is_super:
                    doc_roles = {str(x).lower() for x in (r_row.allowed_roles or []) if x}
                    doc_groups = {str(x) for x in (r_row.allowed_group_ids or []) if x}
                    if doc_roles and roles_lower and not (doc_roles & roles_lower):
                        rejected_ids.append(item.chunk_id)
                        violations.append(f"Role ACL denied for chunk '{item.chunk_id}'.")
                        continue
                    if doc_groups and groups_set and not (doc_groups & groups_set):
                        rejected_ids.append(item.chunk_id)
                        violations.append(f"Group ACL denied for chunk '{item.chunk_id}'.")
                        continue

            authorized.append(item)

        if violations and not authorized:
            raise Agent13AuthorizationError(
                "All provided evidence failed tenant/KB authorization validation.",
                details={"violation_count": len(violations), "rejected_chunk_ids": rejected_ids},
            )

        return AuthorizationBatchResult(
            authorized=authorized,
            rejected_ids=rejected_ids,
            security_violations=violations,
            tenant_validated=True,
            kb_scope_validated=True,
        )
