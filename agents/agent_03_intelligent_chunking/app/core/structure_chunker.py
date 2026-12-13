"""Structure-aware chunker preserving headings, sections, and hierarchy."""
from typing import Optional
from agents.agent_03_intelligent_chunking.app.core.recursive_chunker import RecursiveChunker
from agents.agent_03_intelligent_chunking.app.core.structure_analyzer import (
    DocumentSection,
    DocumentStructureAnalyzer,
)


class StructureAwareChunker:
    """Splits documents along structural boundaries (sections, headings, sub-headings)."""

    def __init__(self, max_chunk_size: int = 1000, chunk_overlap: int = 100):
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap
        self._fallback_chunker = RecursiveChunker(chunk_size=max_chunk_size, chunk_overlap=chunk_overlap)

    def chunk_by_structure(
        self,
        text: str,
        document_title: Optional[str] = None,
        pages_text: Optional[list[dict]] = None
    ) -> list[dict]:
        """Splits document preserving section hierarchy and section-path metadata."""
        structure = DocumentStructureAnalyzer.analyze_structure(
            text=text,
            document_title=document_title,
            pages_text=pages_text
        )

        structured_chunks: list[dict] = []

        for section in structure.sections:
            sec_content = section.content.strip()
            if not sec_content:
                continue

            # If section content fits in one chunk, keep it intact
            if len(sec_content) <= self.max_chunk_size:
                structured_chunks.append({
                    "content": sec_content,
                    "section_title": section.title,
                    "section_path": section.section_path,
                    "page_number": section.page_number,
                    "level": section.level,
                    "start_char": section.start_char,
                    "end_char": section.end_char
                })
            else:
                # If section exceeds max chunk size, recursively split within section boundary
                sub_parts = self._fallback_chunker.split_text(sec_content)
                cum_char = section.start_char
                for sub in sub_parts:
                    sub_len = len(sub)
                    structured_chunks.append({
                        "content": sub,
                        "section_title": section.title,
                        "section_path": section.section_path,
                        "page_number": section.page_number,
                        "level": section.level,
                        "start_char": cum_char,
                        "end_char": cum_char + sub_len
                    })
                    cum_char += sub_len + 1

        return structured_chunks

