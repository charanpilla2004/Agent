"""Content type classifier identifying prose, tables, code, lists, and key-values."""
import re
from typing import Optional
from agents.agent_03_intelligent_chunking.app.schemas.routing_schema import ContentType


class ContentTypeClassifier:
    """Classifies content blocks to determine the optimal chunking strategy."""

    # Patterns for structured content
    MD_TABLE_PATTERN = re.compile(r"^\|?.+?\|.+?\|?$", re.MULTILINE)
    TABLE_SEPARATOR_PATTERN = re.compile(r"\|?\s*[-:]{2,}\s*\|\s*[-:]{2,}\s*\|?", re.MULTILINE)
    
    CODE_KEYWORD_PATTERN = re.compile(
        r"^(?:import |from \w+ import|def \w+\(|class \w+|function\s*\(|const \w+\s*=|var \w+\s*=|let \w+\s*=|SELECT .+ FROM|INSERT INTO|CREATE TABLE|\s*{\s*$|\s*}\s*$)",
        re.MULTILINE | re.IGNORECASE
    )
    
    LIST_ITEM_PATTERN = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+", re.MULTILINE)
    KEY_VALUE_PATTERN = re.compile(r"^\s*([A-Za-z0-9_\-\s]{2,40})\s*:\s*(.+)$", re.MULTILINE)

    @classmethod
    def classify_block(cls, text: str) -> ContentType:
        """Determines the content type of a block of text."""
        stripped = text.strip()
        if not stripped:
            return ContentType.PROSE

        lines = [line.strip() for line in stripped.split("\n") if line.strip()]
        total_lines = len(lines)

        # 1. Table Detection: Markdown tables or repeated column delimiters
        table_separator = cls.TABLE_SEPARATOR_PATTERN.search(stripped)
        if table_separator:
            return ContentType.TABLE

        pipe_lines = sum(1 for line in lines if line.count("|") >= 2)
        if total_lines >= 2 and (pipe_lines / total_lines) >= 0.6:
            return ContentType.TABLE

        # 2. Code Detection: programming language syntax or structured JSON/SQL
        code_matches = len(cls.CODE_KEYWORD_PATTERN.findall(stripped))
        if code_matches >= 2 or (total_lines <= 5 and code_matches >= 1 and (";" in stripped or "{" in stripped or "def " in stripped)):
            return ContentType.CODE
        if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
            return ContentType.CODE

        # 3. List Detection: predominantly bullet points or numbered lists
        list_lines = len(cls.LIST_ITEM_PATTERN.findall(stripped))
        if total_lines >= 2 and (list_lines / total_lines) >= 0.5:
            return ContentType.LIST

        # 4. Key-Value Detection: repeated "Key: Value" lines typical in invoices and reports
        kv_lines = len(cls.KEY_VALUE_PATTERN.findall(stripped))
        if total_lines >= 3 and (kv_lines / total_lines) >= 0.6:
            return ContentType.KEY_VALUE

        # 5. Default: Narrative Prose
        return ContentType.PROSE

