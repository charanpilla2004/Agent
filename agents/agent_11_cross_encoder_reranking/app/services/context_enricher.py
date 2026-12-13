"""Bounded Metadata & Parent Context Enricher for Cross-Encoder Input Preparation."""
from typing import List

from agents.agent_11_cross_encoder_reranking.app.config.settings import settings
from agents.agent_11_cross_encoder_reranking.app.services.candidate_preprocessor import (
    CandidatePreprocessor,
    PreparedCandidate,
)


class ContextEnricher:
    """Adds non-duplicated document/section metadata headers while preserving original text & provenance."""

    @staticmethod
    def enrich(
        items: List[PreparedCandidate],
        *,
        enabled: bool = True,
    ) -> List[PreparedCandidate]:
        if not enabled:
            for item in items:
                item.enriched_text = item.prepared_text
            return items

        for item in items:
            meta = item.candidate.metadata or {}
            doc_name = str(meta.get("document_name") or "").strip()
            sec_title = str(meta.get("section_title") or "").strip()
            sec_path = meta.get("section_path")
            sec_path_str = " > ".join(str(s).strip() for s in sec_path if str(s).strip()) if isinstance(sec_path, list) else str(sec_path or "").strip()

            header_parts: List[str] = []
            if doc_name and doc_name.lower() not in item.prepared_text[:120].lower():
                header_parts.append(f"Document: {doc_name}")
            section_label = sec_path_str or sec_title
            if section_label and section_label.lower() not in item.prepared_text[:160].lower():
                header_parts.append(f"Section: {section_label}")

            parts: List[str] = []
            if header_parts:
                parts.append(" | ".join(header_parts))
            parts.append(item.prepared_text)

            # Optionally attach bounded parent excerpt if materially longer & not already duplicated
            parent_raw = item.candidate.parent_text
            if parent_raw and parent_raw.strip() and parent_raw.strip() != item.original_text.strip():
                cleaned_parent = CandidatePreprocessor.clean_for_model(parent_raw)
                if cleaned_parent and item.prepared_text[:80] not in cleaned_parent:
                    excerpt = cleaned_parent[: settings.CONTEXT_MAX_PARENT_CHARS]
                    parts.append(f"Context: {excerpt}")

            item.enriched_text = "\n".join(parts)

        return items
