"""Section 6: Conditional Neighboring Chunk Retriever Using Agent 3 Sequential Ordering."""
import re
from typing import Dict, List, Optional, Set, Tuple
from sqlalchemy.orm import Session

from database.models import ChunkModel, DocumentModel
from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    CitationProvenance,
    WorkingEvidence,
)

_CONTINUATION_END_RE = re.compile(r"(?:[:,;\-]|\b(?:except|unless|including|following|such as|see below)\b)\s*$", re.IGNORECASE)
_CONTINUATION_START_RE = re.compile(r"^\s*(?:[a-z]|however\b|except\b|unless\b|provided that\b|\d+\.)", re.IGNORECASE)


def _tokenize_simple(text: str) -> Set[str]:
    return {w.lower() for w in re.findall(r"[a-z0-9]{2,}", text or "")}


class NeighborChunkRetriever:
    """Conditionally fetches same-tenant, same-document, same-section adjacent chunks when structural continuity is needed."""

    @staticmethod
    def _needs_neighbors(item: WorkingEvidence) -> bool:
        txt = (item.assembled_text or "").strip()
        if item.expansion_origin in ("parent_full",):
            return False
        return bool(_CONTINUATION_END_RE.search(txt) or _CONTINUATION_START_RE.search(txt) or len(txt) < 220)

    @staticmethod
    def retrieve_neighbors(
        *,
        tenant_id: str,
        original_query: str,
        evidence: List[WorkingEvidence],
        db_session: Optional[Session],
        allow_neighbor_retrieval: bool = True,
        max_neighbors_per_item: int = settings.MAX_NEIGHBORS_PER_EVIDENCE,
    ) -> Tuple[List[WorkingEvidence], int, List[str]]:
        warnings: List[str] = []
        if not evidence or not allow_neighbor_retrieval or db_session is None:
            return evidence, 0, warnings

        q_tokens = _tokenize_simple(original_query)
        existing_ids: Set[str] = {e.chunk_id for e in evidence}
        neighbor_count = 0
        updated: List[WorkingEvidence] = []

        for item in evidence:
            if item.chunk_index is None or not NeighborChunkRetriever._needs_neighbors(item):
                updated.append(item)
                continue

            # Query database strictly enforcing tenant_id, document_id, and active lifecycle check
            doc_row = (
                db_session.query(DocumentModel)
                .filter(DocumentModel.tenant_id == tenant_id, DocumentModel.id == item.document_id)
                .first()
            )
            if doc_row is not None:
                if str(getattr(doc_row, "status", "")).lower() in ("deleted", "revoked", "failed"):
                    updated.append(item)
                    continue
                if item.document_version is not None and doc_row.version is not None and int(item.document_version) != int(doc_row.version):
                    warnings.append(f"Neighbor version check skipped revoked/stale document '{item.document_id}'.")
                    updated.append(item)
                    continue

            lo_idx = max(0, int(item.chunk_index) - max_neighbors_per_item)
            hi_idx = int(item.chunk_index) + max_neighbors_per_item
            q = (
                db_session.query(ChunkModel)
                .filter(
                    ChunkModel.tenant_id == tenant_id,
                    ChunkModel.document_id == item.document_id,
                    ChunkModel.chunk_index >= lo_idx,
                    ChunkModel.chunk_index <= hi_idx,
                    ChunkModel.id != item.chunk_id,
                )
                .order_by(ChunkModel.chunk_index.asc())
            )
            neighbors = q.all()

            merged_parts: List[str] = [item.assembled_text]
            new_cits = list(item.consolidated_citations)
            tokens_used = 0
            added_for_item = 0

            for nb in neighbors:
                if added_for_item >= max_neighbors_per_item:
                    break
                if nb.id in existing_ids:
                    continue
                # Respect section boundary when both section paths are explicitly set
                if item.section_path and nb.section_path and nb.section_path != item.section_path:
                    continue
                nb_text = (nb.content or "").strip()
                if not nb_text:
                    continue
                nb_tokens = _tokenize_simple(nb_text)
                structural_rel = len(q_tokens & nb_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
                has_exception_cue = bool(re.search(r"\b(?:except|unless|however|subject to|provided that|exempt)\b", nb_text, re.IGNORECASE))
                if not has_exception_cue and structural_rel < settings.NEIGHBOR_RELEVANCE_THRESHOLD:
                    continue

                nb_tok_count = len(nb_text.split())
                if tokens_used + nb_tok_count > settings.MAX_NEIGHBOR_EXPANSION_TOKENS:
                    continue

                tokens_used += nb_tok_count
                existing_ids.add(nb.id)
                added_for_item += 1
                neighbor_count += 1

                if nb.chunk_index < item.chunk_index:
                    merged_parts.insert(0, nb_text)
                    exp_tag = "neighbor_prev"
                else:
                    merged_parts.append(nb_text)
                    exp_tag = "neighbor_next"

                new_cits.append(
                    CitationProvenance(
                        citation_id=f"CIT-{nb.id}",
                        tenant_id=nb.tenant_id,
                        knowledge_base_id=item.knowledge_base_id,
                        document_id=nb.document_id,
                        document_version=item.document_version,
                        chunk_id=nb.id,
                        parent_chunk_id=nb.parent_chunk_id,
                        source_filename=item.source_filename,
                        page_start=nb.page_number,
                        page_end=nb.page_number,
                        section_path=nb.section_path,
                        source_hash=nb.content_hash,
                        retrieval_origin=item.retrieval_origin,
                        expansion_origin=exp_tag,
                    )
                )

            if added_for_item > 0:
                combined = "\n".join(merged_parts)
                updated.append(
                    item.model_copy(
                        update={
                            "assembled_text": combined,
                            "expansion_origin": item.expansion_origin or "neighbor_expanded",
                            "consolidated_citations": new_cits,
                        }
                    )
                )
            else:
                updated.append(item)

        return updated, neighbor_count, warnings
