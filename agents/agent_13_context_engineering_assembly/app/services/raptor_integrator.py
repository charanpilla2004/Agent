"""Section 16: Optional RAPTOR Hierarchical Summary Integration & Conflict Checker."""
import re
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from database.models import DocumentMetadataRegistryModel
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    RaptorContextSummaryRecord,
    WorkingEvidence,
)
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import RaptorSummaryInput

_NUM_PAT = re.compile(r"\b\d+(?:\.\d+)?\b")
_NEG_PAT = re.compile(r"\b(?:not|never|no|prohibited|forbidden|exempt)\b", re.IGNORECASE)


class RaptorSummaryIntegrator:
    """Validates optional hierarchical summaries against tenant scope, versions & leaf evidence without overriding sources."""

    @staticmethod
    def integrate(
        *,
        tenant_id: str,
        allowed_kb_ids: List[str],
        raptor_inputs: List[RaptorSummaryInput],
        evidence: List[WorkingEvidence],
        db_session: Optional[Session] = None,
    ) -> Tuple[List[RaptorContextSummaryRecord], List[str]]:
        warnings: List[str] = []
        allowed_kbs = {k.strip() for k in allowed_kb_ids if k and k.strip()}
        doc_version_map: Dict[str, int] = {
            e.document_id: e.document_version for e in evidence if e.document_version is not None
        }
        leaf_by_doc: Dict[str, List[WorkingEvidence]] = {}
        for e in evidence:
            leaf_by_doc.setdefault(e.document_id, []).append(e)

        candidates = list(raptor_inputs or [])

        # Also check DB MetadataRegistry for document executive summaries if caller supplied none
        if not candidates and db_session is not None and leaf_by_doc:
            try:
                rows = (
                    db_session.query(DocumentMetadataRegistryModel)
                    .filter(
                        DocumentMetadataRegistryModel.tenant_id == tenant_id,
                        DocumentMetadataRegistryModel.document_id.in_(list(leaf_by_doc.keys())),
                        DocumentMetadataRegistryModel.is_active == True,  # noqa: E712
                    )
                    .all()
                )
                for r in rows:
                    sum_txt = getattr(r, "summary", None) or getattr(r, "executive_summary", None)
                    if sum_txt and str(sum_txt).strip():
                        candidates.append(
                            RaptorSummaryInput(
                                summary_id=f"RAPTOR-DOC-{r.document_id}",
                                tenant_id=r.tenant_id,
                                knowledge_base_id=r.knowledge_base_id,
                                document_id=r.document_id,
                                document_version=r.version,
                                level="document",
                                summary_text=str(sum_txt).strip(),
                                leaf_chunk_ids=[e.chunk_id for e in leaf_by_doc.get(r.document_id, [])],
                            )
                        )
            except Exception:
                pass

        integrated: List[RaptorContextSummaryRecord] = []
        for s in candidates:
            if s.tenant_id.strip() != tenant_id.strip():
                warnings.append(f"Cross-tenant RAPTOR summary '{s.summary_id}' blocked.")
                continue
            if allowed_kbs and s.knowledge_base_id and s.knowledge_base_id.strip() not in allowed_kbs:
                warnings.append(f"Unauthorized KB RAPTOR summary '{s.summary_id}' blocked.")
                continue
            expected_ver = doc_version_map.get(s.document_id)
            if expected_ver is not None and s.document_version is not None and int(s.document_version) != int(expected_ver):
                warnings.append(f"Version mismatch on RAPTOR summary '{s.summary_id}'; skipped stale summary.")
                continue

            # Verify summary does not contradict its underlying leaf chunks
            leaf_items = leaf_by_doc.get(s.document_id, [])
            sum_nums = set(_NUM_PAT.findall(s.summary_text))
            sum_neg = bool(_NEG_PAT.search(s.summary_text))
            conflict_found = False
            conflict_note: Optional[str] = None
            if leaf_items:
                leaf_text_joined = " ".join(li.assembled_text for li in leaf_items)
                leaf_nums = set(_NUM_PAT.findall(leaf_text_joined))
                leaf_neg = bool(_NEG_PAT.search(leaf_text_joined))
                if sum_nums and leaf_nums and not (sum_nums <= leaf_nums):
                    conflict_found = True
                    conflict_note = "RAPTOR summary numeric values differ from retrieved leaf chunks; treat leaf evidence as authoritative."
                    warnings.append(conflict_note)
                elif sum_neg != leaf_neg and len(leaf_items) == 1:
                    conflict_found = True
                    conflict_note = "RAPTOR summary polarity differs from leaf evidence; rely on leaf citation."
                    warnings.append(conflict_note)

            integrated.append(
                RaptorContextSummaryRecord(
                    summary_id=s.summary_id,
                    document_id=s.document_id,
                    document_version=s.document_version,
                    tenant_id=s.tenant_id,
                    knowledge_base_id=s.knowledge_base_id,
                    level=s.level,
                    section_path=s.section_path,
                    summary_text=s.summary_text,
                    leaf_chunk_ids=list(s.leaf_chunk_ids or [li.chunk_id for li in leaf_items]),
                    has_conflict_with_leaf=conflict_found,
                    conflict_note=conflict_note,
                )
            )

        return integrated, warnings
