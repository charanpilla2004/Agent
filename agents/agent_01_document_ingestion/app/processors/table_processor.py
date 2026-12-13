"""Table structure processor, reconstruction, and Markdown/HTML serialization."""
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.table_schema import (
    ExtractedTable,
    TableCell,
)


class TableProcessor:
    """Processes extracted table matrices into clean markdown and semantic representations."""

    @classmethod
    def process_raw_table(cls, table_id: str, page_number: int, matrix: list[list[Any]], caption: str | None = None) -> ExtractedTable:
        """Converts 2D matrix into a normalized ExtractedTable."""
        if not matrix:
            return ExtractedTable(
                table_id=table_id,
                page_number=page_number,
                num_rows=0,
                num_cols=0,
                headers=[],
                rows=[],
                markdown="",
                html="",
                caption=caption,
            )

        # Clean cells
        cleaned_matrix = [
            [str(cell or "").strip().replace("\n", " ") for cell in row]
            for row in matrix
        ]

        # Determine dimensions
        num_rows = len(cleaned_matrix)
        num_cols = max(len(row) for row in cleaned_matrix) if num_rows > 0 else 0

        # Pad uneven rows
        for row in cleaned_matrix:
            while len(row) < num_cols:
                row.append("")

        headers = cleaned_matrix[0] if num_rows > 0 else []
        rows = cleaned_matrix[1:] if num_rows > 1 else []

        # Markdown representation
        md_lines = []
        if headers:
            md_lines.append("| " + " | ".join(headers) + " |")
            md_lines.append("| " + " | ".join(["---"] * num_cols) + " |")
        for r in rows:
            md_lines.append("| " + " | ".join(r) + " |")
        markdown_str = "\n".join(md_lines)

        # HTML representation
        html_parts = ["<table border='1'>"]
        if headers:
            html_parts.append("  <thead><tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr></thead>")
        html_parts.append("  <tbody>")
        for r in rows:
            html_parts.append("    <tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
        html_parts.append("  </tbody>")
        html_parts.append("</table>")
        html_str = "\n".join(html_parts)

        # Build TableCell objects
        cells: list[TableCell] = []
        for r_idx, row in enumerate(cleaned_matrix):
            for c_idx, val in enumerate(row):
                cells.append(
                    TableCell(
                        row_index=r_idx,
                        col_index=c_idx,
                        text=val,
                        is_header=(r_idx == 0),
                    )
                )

        return ExtractedTable(
            table_id=table_id,
            page_number=page_number,
            num_rows=num_rows,
            num_cols=num_cols,
            headers=headers,
            rows=rows,
            cells=cells,
            markdown=markdown_str,
            html=html_str,
            caption=caption,
        )

