"""Section 4: Evidence Preprocessing Service — Security Tenant Check, Safe Normalization & Provenance."""
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from agents.agent_12_evidence_evaluation_adaptive.app.config.settings import settings
from agents.agent_12_evidence_evaluation_adaptive.app.exceptions import Agent12SecurityViolationError
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.evaluation_schema import PreprocessedEvidence
from agents.agent_12_evidence_evaluation_adaptive.app.schemas.input_schema import EvidenceItemInput

# Preserve newlines/tabs/tables while stripping unexpected control chars
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INLINE_SPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass
class PreprocessBatchResult:
    usable: List[PreprocessedEvidence]
    invalid: List[PreprocessedEvidence]
    security_blocked_ids: List[str]
    exact_duplicate_count: int


def safe_normalize_evaluation_text(raw_text: str) -> str:
    """Applies Unicode NFC and preserves numbers, punctuation, tables, code blocks, and line structure."""
    text = unicodedata.normalize("NFC", raw_text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHAR_RE.sub("", text)
    lines = [_INLINE_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines).strip()
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    if len(normalized) > settings.MAX_EVALUATION_TEXT_CHARS:
        normalized = normalized[: settings.MAX_EVALUATION_TEXT_CHARS]
    return normalized


def compute_sha256_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EvidencePreprocessor:
    """Validates tenant ownership, hashes content, detects exact duplicates, and audits missing metadata."""

    _RECOMMENDED_METADATA = (
        "document_type",
        "document_status",
        "authority_level",
        "effective_from",
        "document_version",
    )

    def preprocess(
        self,
        *,
        expected_tenant_id: str,
        evidence_items: List[EvidenceItemInput],
        document_metadata_map: Optional[Dict[str, Dict]] = None,
        fail_fast_on_security: bool = True,
    ) -> PreprocessBatchResult:
        doc_meta_map = document_metadata_map or {}
        usable: List[PreprocessedEvidence] = []
        invalid: List[PreprocessedEvidence] = []
        security_blocked_ids: List[str] = []
        seen_hashes: Dict[str, str] = {}
        exact_dup_count = 0

        for item in evidence_items[: settings.MAX_EVIDENCE_INPUT_COUNT]:
            # Critical Security Gate: tenant mismatch triggers security block, never silent filtering
            if item.tenant_id.strip() != expected_tenant_id.strip():
                security_blocked_ids.append(item.chunk_id)
                if fail_fast_on_security:
                    raise Agent12SecurityViolationError(
                        f"Cross-tenant evidence detected: chunk '{item.chunk_id}' belongs to "
                        f"tenant '{item.tenant_id}', expected '{expected_tenant_id}'.",
                        details={
                            "chunk_id": item.chunk_id,
                            "evidence_tenant_id": item.tenant_id,
                            "expected_tenant_id": expected_tenant_id,
                        },
                    )
                continue

            doc_extra = dict(doc_meta_map.get(item.document_id, {}) or {})
            original_text = item.chunk_text or ""
            normalized_text = safe_normalize_evaluation_text(original_text)
            computed_hash = item.content_hash or compute_sha256_hash(normalized_text)

            merged_doc_version = item.document_version if item.document_version is not None else doc_extra.get("document_version")
            merged_doc_type = item.document_type or doc_extra.get("document_type")
            merged_doc_status = item.document_status or doc_extra.get("document_status")
            merged_approval = item.approval_status or doc_extra.get("approval_status")
            merged_auth_level = item.authority_level or doc_extra.get("authority_level")
            merged_auth_tier = item.authority_tier if item.authority_tier is not None else doc_extra.get("authority_tier")
            merged_eff_from = item.effective_from or doc_extra.get("effective_from")
            merged_eff_to = item.effective_to or doc_extra.get("effective_to")
            merged_created = item.created_at or doc_extra.get("created_at")
            merged_updated = item.updated_at or doc_extra.get("updated_at")
            merged_jurisdiction = item.jurisdiction or doc_extra.get("jurisdiction")
            merged_department = item.department or doc_extra.get("department")
            merged_superseded = item.superseded_by or doc_extra.get("superseded_by")
            merged_revoked = item.is_revoked if item.is_revoked is not None else doc_extra.get("is_revoked")
            merged_draft = item.is_draft if item.is_draft is not None else doc_extra.get("is_draft")

            missing_fields: List[str] = []
            field_check = {
                "document_type": merged_doc_type,
                "document_status": merged_doc_status,
                "authority_level": merged_auth_level or merged_auth_tier,
                "effective_from": merged_eff_from,
                "document_version": merged_doc_version,
            }
            for fname in self._RECOMMENDED_METADATA:
                if field_check.get(fname) is None:
                    missing_fields.append(fname)

            is_valid = bool(normalized_text)
            invalid_reason = None if is_valid else "empty_chunk_text"

            duplicate_of = seen_hashes.get(computed_hash)
            is_exact_dup = duplicate_of is not None
            if not is_exact_dup and is_valid:
                seen_hashes[computed_hash] = item.chunk_id
            elif is_exact_dup:
                exact_dup_count += 1

            prep = PreprocessedEvidence(
                chunk_id=item.chunk_id,
                parent_chunk_id=item.parent_chunk_id,
                document_id=item.document_id,
                tenant_id=item.tenant_id,
                knowledge_base_id=item.knowledge_base_id,
                original_text=original_text,
                normalized_text=normalized_text,
                content_hash=computed_hash,
                is_exact_duplicate=is_exact_dup,
                duplicate_of_chunk_id=duplicate_of,
                is_valid=is_valid,
                invalid_reason=invalid_reason,
                missing_metadata_fields=missing_fields,
                retrieval_score=item.retrieval_score,
                fusion_score=item.fusion_score,
                reranking_score=item.reranking_score,
                retrieval_source=item.retrieval_source,
                retrieval_sources=list(item.retrieval_sources or ([item.retrieval_source] if item.retrieval_source else [])),
                query_ids=list(item.query_ids or []),
                subquestion_ids=list(item.subquestion_ids or []),
                document_version=merged_doc_version,
                document_type=merged_doc_type,
                document_status=merged_doc_status,
                approval_status=merged_approval,
                authority_level=merged_auth_level,
                authority_tier=merged_auth_tier,
                effective_from=merged_eff_from,
                effective_to=merged_eff_to,
                created_at=merged_created,
                updated_at=merged_updated,
                page_number=item.page_number,
                jurisdiction=merged_jurisdiction,
                department=merged_department,
                superseded_by=merged_superseded,
                is_revoked=merged_revoked,
                is_draft=merged_draft,
                external_source=item.external_source,
                section_metadata=dict(item.section_metadata or {}),
                source_metadata=dict(item.source_metadata or {}),
                embedding=list(item.embedding) if item.embedding is not None else None,
            )

            if is_valid:
                usable.append(prep)
            else:
                invalid.append(prep)

        return PreprocessBatchResult(
            usable=usable,
            invalid=invalid,
            security_blocked_ids=security_blocked_ids,
            exact_duplicate_count=exact_dup_count,
        )
