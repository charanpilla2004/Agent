"""Unit tests for document normalizer, cleaner, reading order, and hierarchy."""
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.normalizer import (
    DocumentNormalizer,
)
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import BoundingBox, ElementReference, PageManifest


def test_normalizer_cleans_and_orders():
    pages = [PageManifest(page_number=1, classification="digital")]
    elements = [
        ElementReference(
            element_id="elem_2",
            page_number=1,
            reading_order_index=5,
            element_type=ContentElementType.PARAGRAPH,
            text="Second paragraph with ﬁ ligatures.",
            bounding_box=BoundingBox(x0=0.1, y0=0.3, x1=0.9, y1=0.4),
        ),
        ElementReference(
            element_id="elem_1",
            page_number=1,
            reading_order_index=1,
            element_type=ContentElementType.SECTION_HEADING,
            text="Main Title",
            bounding_box=BoundingBox(x0=0.1, y0=0.1, x1=0.9, y1=0.2),
        ),
    ]

    normalized = DocumentNormalizer.normalize(pages, elements, tenant_id="test_tenant")

    assert len(normalized) == 2
    # Verify reading order indices 1, 2
    assert normalized[0].reading_order_index == 1
    assert normalized[1].reading_order_index == 2
    # Check ligature fi replacement
    assert "fi" in normalized[1].text
    # Check tenant enrichment
    assert normalized[0].properties.get("tenant_id") == "test_tenant"
    # Check parent hierarchy assignment
    assert normalized[1].parent_element_id == normalized[0].element_id

