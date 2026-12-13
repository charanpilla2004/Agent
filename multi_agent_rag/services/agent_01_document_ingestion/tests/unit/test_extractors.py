"""Unit tests for extractors (CSV, HTML, etc.)."""
import tempfile
from pathlib import Path
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.csv_extractor import (
    CsvExtractor,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.extractors.html_extractor import (
    HtmlExtractor,
)
from multi_agent_rag.shared.common.constants import ContentElementType


def test_csv_extractor():
    csv_data = "col1,col2,col3\nval1,val2,val3\nval4,val5,val6\n"
    with tempfile.NamedTemporaryFile("w+", suffix=".csv", delete=False) as f:
        f.write(csv_data)
        f_path = Path(f.name)

    try:
        extractor = CsvExtractor()
        res = extractor.extract(f_path)
        assert res.total_pages == 1
        assert len(res.elements) == 1
        assert res.elements[0].element_type == ContentElementType.TABLE
        assert "col1 | col2 | col3" in res.elements[0].text
    finally:
        f_path.unlink()


def test_html_extractor():
    html_data = "<html><body><h1>Title</h1><p>Sample paragraph</p></body></html>"
    with tempfile.NamedTemporaryFile("w+", suffix=".html", delete=False) as f:
        f.write(html_data)
        f_path = Path(f.name)

    try:
        extractor = HtmlExtractor()
        res = extractor.extract(f_path)
        assert res.total_pages == 1
        assert len(res.elements) == 2
        assert res.elements[0].element_type == ContentElementType.TITLE
        assert res.elements[1].element_type == ContentElementType.PARAGRAPH
    finally:
        f_path.unlink()

