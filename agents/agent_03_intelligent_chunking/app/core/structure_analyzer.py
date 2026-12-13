"""Document structure analyzer detecting headings, sections, lists, and hierarchy."""
import re
from typing import Optional
from pydantic import BaseModel, Field


class DocumentSection(BaseModel):
    """Hierarchical section within a document."""
    section_id: str
    title: str
    level: int  # 1 for H1, 2 for H2, 3 for H3, etc.
    section_path: str  # e.g., "Executive Summary > Financials > Margins"
    page_number: int = 1
    content: str = ""
    start_char: int = 0
    end_char: int = 0
    subsections: list["DocumentSection"] = Field(default_factory=list)


class StructureAnalysisResult(BaseModel):
    """Overall document layout hierarchy."""
    document_title: str = "Document"
    total_sections: int = 0
    sections: list[DocumentSection] = Field(default_factory=list)
    has_explicit_headings: bool = False
    average_section_length: int = 0


class DocumentStructureAnalyzer:
    """Analyzes text and page blocks to extract structured document hierarchy."""

    # Heading patterns: Markdown #, numbered 1.1, uppercase short lines, and standard titles
    MD_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
    NUMBERED_HEADING_PATTERN = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^\n]{2,80})$", re.MULTILINE)
    UPPERCASE_HEADING_PATTERN = re.compile(r"^([A-Z0-9\s,.:\-_/]{4,70})$", re.MULTILINE)

    @classmethod
    def analyze_structure(
        cls,
        text: str,
        document_title: Optional[str] = None,
        pages_text: Optional[list[dict]] = None
    ) -> StructureAnalysisResult:
        """Extracts hierarchical sections, headings, and section-paths from document content."""
        if not text or not text.strip():
            return StructureAnalysisResult(document_title=document_title or "Untitled Document")

        title = document_title or "Document"
        sections: list[DocumentSection] = []
        lines = text.split("\n")
        current_path: list[str] = [title]
        current_content: list[str] = []
        current_section_title = "Overview"
        current_level = 1
        current_page = 1
        section_idx = 0

        # Build page offset map if provided
        page_char_ranges = []
        cum_char = 0
        if pages_text:
            for p in pages_text:
                p_num = p.get("page_number", 1)
                p_text = p.get("text", "")
                p_len = len(p_text)
                page_char_ranges.append((cum_char, cum_char + p_len, p_num))
                cum_char += p_len + 2  # plus newline

        def get_page_for_offset(offset: int) -> int:
            for start, end, p_num in page_char_ranges:
                if start <= offset <= end:
                    return p_num
            return current_page

        char_offset = 0
        for line in lines:
            line_len = len(line) + 1
            stripped = line.strip()

            if not stripped:
                char_offset += line_len
                continue

            # Check if line is a heading
            heading_info = cls._detect_heading(stripped)
            if heading_info:
                # Flush previous section
                if current_content:
                    sec_text = "\n".join(current_content).strip()
                    if sec_text:
                        section_idx += 1
                        sec_page = get_page_for_offset(char_offset - len(sec_text))
                        path_str = " > ".join(current_path)
                        sections.append(DocumentSection(
                            section_id=f"sec_{section_idx}",
                            title=current_section_title,
                            level=current_level,
                            section_path=path_str,
                            page_number=sec_page,
                            content=sec_text,
                            start_char=max(0, char_offset - len(sec_text) - 1),
                            end_char=char_offset
                        ))
                    current_content = []

                new_level, new_title = heading_info
                current_level = new_level
                current_section_title = new_title

                # Maintain hierarchical section path
                if current_level == 1:
                    current_path = [title, new_title]
                elif current_level == 2:
                    current_path = [title, current_path[1] if len(current_path) > 1 else "General", new_title]
                else:
                    current_path = current_path[:current_level] + [new_title]

            else:
                current_content.append(line)

            char_offset += line_len

        # Flush final section
        if current_content:
            sec_text = "\n".join(current_content).strip()
            if sec_text:
                section_idx += 1
                sec_page = get_page_for_offset(char_offset - len(sec_text))
                path_str = " > ".join(current_path)
                sections.append(DocumentSection(
                    section_id=f"sec_{section_idx}",
                    title=current_section_title,
                    level=current_level,
                    section_path=path_str,
                    page_number=sec_page,
                    content=sec_text,
                    start_char=max(0, char_offset - len(sec_text) - 1),
                    end_char=char_offset
                ))

        # Fallback if no explicit headings were found: single document section
        if not sections and text.strip():
            sections.append(DocumentSection(
                section_id="sec_1",
                title=title,
                level=1,
                section_path=title,
                page_number=1,
                content=text.strip(),
                start_char=0,
                end_char=len(text)
            ))

        avg_len = sum(len(s.content) for s in sections) // max(1, len(sections))

        return StructureAnalysisResult(
            document_title=title,
            total_sections=len(sections),
            sections=sections,
            has_explicit_headings=len(sections) > 1,
            average_section_length=avg_len
        )

    @classmethod
    def _detect_heading(cls, line: str) -> Optional[tuple[int, str]]:
        """Detects if a single stripped line is a heading and returns (level, title)."""
        if len(line) < 3 or len(line) > 120:
            return None

        # 1. Markdown heading (# Title)
        md_match = cls.MD_HEADING_PATTERN.match(line)
        if md_match:
            hashes, title = md_match.groups()
            return len(hashes), title.strip()

        # 2. Numbered heading (1. Introduction or 2.1 Overview)
        num_match = cls.NUMBERED_HEADING_PATTERN.match(line)
        if num_match:
            prefix, title = num_match.groups()
            level = prefix.count(".") + 1
            return min(4, level), f"{prefix} {title.strip()}"

        # 3. Uppercase Heading (e.g. "EXECUTIVE SUMMARY" or "READINESS SCORECARD")
        if line.isupper() and len(line.split()) <= 8 and not line.endswith((".", ":", ";")):
            return 2, line.title()

        return None

