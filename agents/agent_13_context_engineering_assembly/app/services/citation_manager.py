"""Section 18: Citation Reconstruction & Non-Fabrication Provenance Validator."""
from typing import List, Tuple

from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import (
    CitationProvenance,
    WorkingEvidence,
)


class CitationManager:
    """Reconstructs & validates source citations without inventing missing filenames or page numbers."""

    _RECOMMENDED_CITATION_FIELDS = (
        "source_filename",
        "page_start",
        "section_path",
        "document_version",
    )

    @staticmethod
    def validate_citations(evidence: List[WorkingEvidence]) -> Tuple[List[WorkingEvidence], bool, List[str]]:
        if not evidence:
            return evidence, True, []

        warnings: List[str] = []
        all_hard_valid = True
        updated: List[WorkingEvidence] = []

        for item in evidence:
            validated_cits: List[CitationProvenance] = []
            cits = list(item.consolidated_citations or [])
            if not cits:
                # Construct truthful base citation from verified WorkingEvidence fields only
                cits = [
                    CitationProvenance(
                        citation_id=f"CIT-{item.chunk_id}",
                        tenant_id=item.tenant_id,
                        knowledge_base_id=item.knowledge_base_id,
                        document_id=item.document_id,
                        document_version=item.document_version,
                        chunk_id=item.chunk_id,
                        parent_chunk_id=item.parent_chunk_id,
                        source_filename=item.source_filename,
                        page_start=item.page_start,
                        page_end=item.page_end,
                        section_path=item.section_path,
                        sentence_ids=list(item.sentence_ids),
                        char_start=item.char_start,
                        char_end=item.char_end,
                        source_hash=item.content_hash,
                        retrieval_origin=item.retrieval_origin,
                        expansion_origin=item.expansion_origin,
                        compression_method=item.compression_method,
                        compression_ratio=item.compression_ratio,
                    )
                ]

            for cit in cits:
                if not cit.document_id or not cit.chunk_id or not cit.tenant_id or not cit.source_hash:
                    all_hard_valid = False
                missing: List[str] = []
                if cit.source_filename is None:
                    missing.append("source_filename")
                if cit.page_start is None:
                    missing.append("page_start")
                if cit.section_path is None:
                    missing.append("section_path")
                if cit.document_version is None:
                    missing.append("document_version")

                is_comp = len(missing) == 0
                if not is_comp:
                    warnings.append(
                        f"Citation '{cit.citation_id}' marked incomplete (missing: {', '.join(missing)}); no values fabricated."
                    )

                validated_cits.append(
                    cit.model_copy(
                        update={
                            "citation_complete": is_comp,
                            "missing_citation_fields": missing,
                        }
                    )
                )

            updated.append(item.model_copy(update={"consolidated_citations": validated_cits}))

        # Deduplicate repeated warnings
        return updated, all_hard_valid, list(dict.fromkeys(warnings))
