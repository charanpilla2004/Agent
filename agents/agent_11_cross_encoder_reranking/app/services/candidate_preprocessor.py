"""Unicode NFC Normalization, Structure-Safe Text Preparation & Chunk-ID Deduplication."""
from dataclasses import dataclass, field
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import RerankCandidateInput

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass
class PreparedCandidate:
    candidate: RerankCandidateInput
    original_text: str
    prepared_text: str
    enriched_text: str = ""
    retrieval_sources: List[str] = field(default_factory=list)
    query_ids: List[str] = field(default_factory=list)
    subquestion_ids: List[str] = field(default_factory=list)


class CandidatePreprocessor:
    """Safely prepares candidate chunk text for Cross-Encoder inference & deduplicates by stable chunk identity."""

    @staticmethod
    def clean_for_model(text: str) -> str:
        """Applies Unicode NFC and preserves table pipes, code indentation, identifiers & line structure."""
        nfc = unicodedata.normalize("NFC", text or "")
        no_ctrl = _CTRL_RE.sub("", nfc)
        # Preserve single/double newlines & markdown tables/code formatting while collapsing horizontal bloat
        lines = [_MULTI_SPACE_RE.sub(" ", ln).rstrip() for ln in no_ctrl.splitlines()]
        joined = "\n".join(lines).strip()
        return _MULTI_NEWLINE_RE.sub("\n\n", joined)

    @classmethod
    def deduplicate_and_prepare(
        cls,
        candidates: List[RerankCandidateInput],
    ) -> List[PreparedCandidate]:
        """Deduplicates strictly on (tenant_id, document_id, document_version, chunk_id).

        Never merges identical text originating from different documents.
        """
        by_key: Dict[tuple[str, str, int, str], PreparedCandidate] = {}

        for cand in candidates:
            cleaned = cls.clean_for_model(cand.text)
            if not cleaned:
                continue

            key = (cand.tenant_id, cand.document_id, cand.document_version, cand.chunk_id)
            existing = by_key.get(key)
            if existing is None:
                by_key[key] = PreparedCandidate(
                    candidate=cand,
                    original_text=cand.text,
                    prepared_text=cleaned,
                    enriched_text=cleaned,
                    retrieval_sources=list(dict.fromkeys(cand.retrieval_sources)),
                    query_ids=list(dict.fromkeys(cand.query_ids)),
                    subquestion_ids=list(dict.fromkeys(cand.subquestion_ids)),
                )
            else:
                merged_sources = list(dict.fromkeys(existing.retrieval_sources + cand.retrieval_sources))
                merged_qids = list(dict.fromkeys(existing.query_ids + cand.query_ids))
                merged_subqs = list(dict.fromkeys(existing.subquestion_ids + cand.subquestion_ids))
                # Preserve better (lower) ranks and higher fusion score
                best_cand = existing.candidate
                best_fusion_rank = min(best_cand.fusion_rank, cand.fusion_rank)
                best_fusion_score = max(best_cand.fusion_score, cand.fusion_score)
                best_dense_rank = min(
                    r for r in (best_cand.dense_rank, cand.dense_rank) if r is not None
                ) if (best_cand.dense_rank is not None or cand.dense_rank is not None) else None
                best_sparse_rank = min(
                    r for r in (best_cand.sparse_rank, cand.sparse_rank) if r is not None
                ) if (best_cand.sparse_rank is not None or cand.sparse_rank is not None) else None

                updated_cand = best_cand.model_copy(
                    update={
                        "fusion_rank": best_fusion_rank,
                        "fusion_score": best_fusion_score,
                        "dense_rank": best_dense_rank,
                        "sparse_rank": best_sparse_rank,
                        "dense_score": best_cand.dense_score if best_cand.dense_score is not None else cand.dense_score,
                        "sparse_score": best_cand.sparse_score if best_cand.sparse_score is not None else cand.sparse_score,
                        "retrieval_sources": merged_sources,
                        "query_ids": merged_qids,
                        "subquestion_ids": merged_subqs,
                    }
                )
                by_key[key] = PreparedCandidate(
                    candidate=updated_cand,
                    original_text=existing.original_text,
                    prepared_text=existing.prepared_text,
                    enriched_text=existing.enriched_text,
                    retrieval_sources=merged_sources,
                    query_ids=merged_qids,
                    subquestion_ids=merged_subqs,
                )

        ordered = list(by_key.values())
        ordered.sort(key=lambda p: (p.candidate.fusion_rank, -p.candidate.fusion_score, p.candidate.chunk_id))
        return ordered
