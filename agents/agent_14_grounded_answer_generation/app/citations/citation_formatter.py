"""Citation Formatter Building Deterministic Human-Readable Source References Without Fabrication."""
from typing import List

from agents.agent_14_grounded_answer_generation.app.models.citation_models import ValidatedCitation


class CitationFormatter:
    """Formats validated citations into readable source labels & serialized dicts."""

    @staticmethod
    def format_label(cit: ValidatedCitation) -> str:
        doc_part = cit.document_name or cit.document_id
        parts = [f"[{cit.chunk_id}] {doc_part}"]
        if cit.document_version is not None:
            parts.append(f"v{cit.document_version}")
        if cit.page is not None:
            parts.append(f"p.{cit.page}")
        if cit.section:
            parts.append(f"({cit.section})")
        return " ".join(parts)

    @staticmethod
    def format_sources_footer(citations: List[ValidatedCitation]) -> str:
        if not citations:
            return ""
        lines = [CitationFormatter.format_label(c) for c in citations if c.is_valid]
        return "\nSources:\n" + "\n".join(f"- {ln}" for ln in lines) if lines else ""
