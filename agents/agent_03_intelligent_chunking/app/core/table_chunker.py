"""Table-aware chunker preserving row-column associations and repeating headers."""
import re
from typing import Optional


class TableAwareChunker:
    """Specialized chunker for tabular data, preventing disconnected values and orphaned rows."""

    def __init__(self, max_rows_per_chunk: int = 15, max_chars_per_chunk: int = 1200):
        self.max_rows_per_chunk = max_rows_per_chunk
        self.max_chars_per_chunk = max_chars_per_chunk

    def chunk_table(self, table_text: str, caption: Optional[str] = None) -> list[str]:
        """Splits large tables into row-grouped chunks with mandatory header repetition."""
        lines = [line.strip() for line in table_text.strip().split("\n") if line.strip()]
        if not lines:
            return []

        # Find header lines
        header_lines: list[str] = []
        data_rows: list[str] = []
        in_header = True

        for i, line in enumerate(lines):
            if in_header:
                header_lines.append(line)
                # Separator line like |---|---| or dashes marks end of header
                if re.match(r"^\|?\s*[-:]{2,}\s*\|", line) or (i > 0 and not line.startswith("|") and "-" in line):
                    in_header = False
                elif i >= 1 and not re.match(r"^\|?\s*[-:]{2,}\s*\|", lines[min(i + 1, len(lines) - 1)]):
                    # Single line header without separator
                    in_header = False
            else:
                data_rows.append(line)

        # If no explicit header was found, use line 0 as header
        if not data_rows and len(header_lines) > 1:
            data_rows = header_lines[1:]
            header_lines = [header_lines[0]]

        header_block = "\n".join(header_lines)
        chunks: list[str] = []
        current_rows: list[str] = []

        for row in data_rows:
            candidate_rows = current_rows + [row]
            candidate_text = f"{header_block}\n" + "\n".join(candidate_rows)

            if len(candidate_rows) > self.max_rows_per_chunk or len(candidate_text) > self.max_chars_per_chunk:
                if current_rows:
                    chunk_body = f"{header_block}\n" + "\n".join(current_rows)
                    if caption:
                        chunk_body = f"[Table Caption: {caption}]\n{chunk_body}"
                    chunks.append(chunk_body)
                    current_rows = [row]
                else:
                    # Single oversized row
                    chunk_body = f"{header_block}\n{row}"
                    if caption:
                        chunk_body = f"[Table Caption: {caption}]\n{chunk_body}"
                    chunks.append(chunk_body)
                    current_rows = []
            else:
                current_rows.append(row)

        if current_rows:
            chunk_body = f"{header_block}\n" + "\n".join(current_rows)
            if caption:
                chunk_body = f"[Table Caption: {caption}]\n{chunk_body}"
            chunks.append(chunk_body)

        return chunks if chunks else [table_text.strip()]

