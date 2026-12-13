"""Tests for DocumentStructureAnalyzer."""
import pytest
from agents.agent_03_intelligent_chunking.app.core.structure_analyzer import (
    DocumentStructureAnalyzer,
)


def test_structure_analyzer_detects_headings():
    sample_text = """# Executive Summary
This is the executive summary section with high level overview.

## Financial Performance
Revenue grew by 24% year over year to $100M.

### Cost Analysis
Operating expenditures remained within expected boundaries.
"""
    result = DocumentStructureAnalyzer.analyze_structure(
        text=sample_text,
        document_title="Sample Financial Report",
        pages_text=[{"page_number": 1, "text": sample_text}],
    )

    assert result.total_sections >= 3
    assert len(result.sections) >= 3
    heading_titles = [s.title for s in result.sections]
    assert any("Executive Summary" in h for h in heading_titles)
    assert any("Financial Performance" in h for h in heading_titles)
    assert any("Cost Analysis" in h for h in heading_titles)


def test_structure_analyzer_fallback_no_headings():
    plain_text = "This is a single block of plain text with no explicit headings or titles."
    result = DocumentStructureAnalyzer.analyze_structure(
        text=plain_text,
        document_title="Plain Document",
    )
    assert result.total_sections == 1
    assert result.sections[0].title == "Overview"
