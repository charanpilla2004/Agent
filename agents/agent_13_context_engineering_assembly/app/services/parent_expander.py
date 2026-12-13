"""Section 5: Conditional Parent-Child Context Expander Integrated with Agent 3 ChunkModel."""
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from agents.agent_08_dense_retrieval.app.repositories.document_repository import DocumentRepository
from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    CitationProvenance,
    WorkingEvidence,
)

_DANGLING_REF_RE = re.compile(
    r"(?:\b(?:see|above|below|aforementioned|herein|thereof|such|except as|subject to|provided that)\b|"
    r"^\s*[a-z])",
    re.IGNORECASE,
)


def _approx_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text or "")))


class ParentChildContextExpander:
    """Conditionally expands child chunks into tenant-verified partial/full parent context from Agent 3 hierarchy."""

    @staticmethod
    def needs_expansion(item: WorkingEvidence, *, query_components_count: int = 1) -> bool:
        txt = (item.original_text or "").strip()
        if not item.parent_chunk_id:
            return False
        # Trigger conditions per Section 5
        if len(txt) < 160:
            return True
        if not txt.endswith((".", "!", "?", "|", ";")):
            return True
        if _DANGLING_REF_RE.search(txt[:90]) or _DANGLING_REF_RE.search(txt[-90:]):
            return True
        if item.coverage_score < 0.70 and query_components_count > 1:
            return True
        return False

    @staticmethod
    def _extract_partial_parent(parent_text: str, child_text: str, max_tokens: int) -> Tuple[str, str]:
        """Extracts a contextual window around child_text inside parent_text unless full parent fits cleanly."""
        if _approx_tokens(parent_text) <= max_tokens:
            return parent_text, "parent_full"

        idx = parent_text.find(child_text[:80]) if child_text else -1
        char_limit = max_tokens * 4
        if idx < 0:
            return parent_text[:char_limit].rsplit(" ", 1)[0] + "...", "parent_partial"

        half = max(200, (char_limit - len(child_text)) // 2)
        start = max(0, idx - half)
        end = min(len(parent_text), idx + len(child_text) + half)
        excerpt = parent_text[start:end].strip()
        if start > 0:
            excerpt = "..." + excerpt
        if end < len(parent_text):
            excerpt = excerpt + "..."
        return excerpt, "parent_partial"

    @staticmethod
    def expand(
        *,
        tenant_id: str,
        evidence: List[WorkingEvidence],
        db_session: Optional[Session],
        allowed_kb_ids: Optional[List[str]] = None,
        allow_expansion: bool = True,
        query_components_count: int = 1,
        chunks_storage_dir: Optional[Path] = None,
    ) -> Tuple[List[WorkingEvidence], int, List[str]]:
        warnings: List[str] = []
        if not evidence or not allow_expansion or db_session is None:
            return evidence, 0, warnings

        candidates_to_expand = [
            e for e in evidence
            if e.parent_chunk_id and ParentChildContextExpander.needs_expansion(e, query_components_count=query_components_count)
        ]
        if not candidates_to_expand:
            return evidence, 0, warnings

        parent_ids = [e.parent_chunk_id for e in candidates_to_expand if e.parent_chunk_id]
        loaded_parents = DocumentRepository.get_chunks_by_ids(
            db_session,
            tenant_id,
            parent_ids,
            chunks_storage_dir=chunks_storage_dir or Path("storage_data/chunks"),
        )
        allowed_kb_set = {k.strip() for k in (allowed_kb_ids or []) if k and k.strip()}

        expanded_parent_cache: Dict[str, str] = {}
        expansion_count = 0
        updated: List[WorkingEvidence] = []

        for item in evidence:
            pid = item.parent_chunk_id
            if not pid or item not in candidates_to_expand:
                updated.append(item)
                continue

            pdata = loaded_parents.get(pid)
            if not pdata:
                warnings.append(f"Parent chunk '{pid}' unavailable or unauthorized for chunk '{item.chunk_id}'; preserved child chunk.")
                updated.append(item)
                continue

            # Strict post-fetch tenant, document, KB, and version validation
            if str(pdata.get("tenant_id", "")).strip() != tenant_id.strip():
                warnings.append(f"Cross-tenant parent '{pid}' rejected during parent expansion.")
                updated.append(item)
                continue
            if str(pdata.get("document_id", "")).strip() != item.document_id.strip():
                warnings.append(f"Parent document mismatch rejected for chunk '{item.chunk_id}'.")
                updated.append(item)
                continue
            p_kb = (pdata.get("custom_metadata") or {}).get("knowledge_base_id")
            if allowed_kb_set and p_kb and p_kb not in allowed_kb_set:
                warnings.append(f"Parent KB scope denied for parent '{pid}'.")
                updated.append(item)
                continue
            p_ver = (pdata.get("custom_metadata") or {}).get("document_version")
            if item.document_version is not None and p_ver is not None and int(item.document_version) != int(p_ver):
                warnings.append(f"Parent version mismatch rejected for parent '{pid}'.")
                updated.append(item)
                continue

            parent_text = str(pdata.get("contextualized_content") or pdata.get("content") or "").strip()
            if not parent_text or pid in expanded_parent_cache:
                updated.append(item)
                continue

            excerpt, exp_mode = ParentChildContextExpander._extract_partial_parent(
                parent_text,
                item.original_text,
                settings.MAX_PARENT_EXPANSION_TOKENS,
            )
            expanded_parent_cache[pid] = excerpt
            expansion_count += 1

            new_hash = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
            new_cit = CitationProvenance(
                citation_id=f"CIT-{item.chunk_id}-PAR",
                tenant_id=item.tenant_id,
                knowledge_base_id=item.knowledge_base_id,
                document_id=item.document_id,
                document_version=item.document_version,
                chunk_id=pid,
                parent_chunk_id=pid,
                source_filename=item.source_filename,
                page_start=pdata.get("page_number") or item.page_start,
                page_end=pdata.get("page_number") or item.page_end,
                section_path=pdata.get("section_path") or item.section_path,
                source_hash=new_hash,
                retrieval_origin=item.retrieval_origin,
                expansion_origin=exp_mode,
            )
            cits = list(item.consolidated_citations)
            cits.append(new_cit)

            updated.append(
                item.model_copy(
                    update={
                        "assembled_text": excerpt,
                        "section_path": pdata.get("section_path") or item.section_path,
                        "expansion_origin": exp_mode,
                        "consolidated_citations": cits,
                    }
                )
            )

        return updated, expansion_count, warnings
