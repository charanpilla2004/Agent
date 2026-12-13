"""Performance benchmarks for hashing, coordinate calculations, and normalization."""
import time
from multi_agent_rag.services.agent_01_document_ingestion.app.transformations.normalizer import (
    DocumentNormalizer,
)
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import BoundingBox, ElementReference, PageManifest


def test_normalization_performance():
    # Benchmark normalization over 1000 elements
    pages = [PageManifest(page_number=i, classification="digital") for i in range(1, 11)]
    elements = [
        ElementReference(
            element_id=f"elem_{i}",
            page_number=(i % 10) + 1,
            reading_order_index=i,
            element_type=ContentElementType.PARAGRAPH,
            text=f"Sample text paragraph number {i} for high throughput performance benchmarking.",
            bounding_box=BoundingBox(x0=0.1, y0=0.1, x1=0.8, y1=0.2),
        )
        for i in range(1, 1001)
    ]

    t0 = time.perf_counter()
    normalized = DocumentNormalizer.normalize(pages, elements, tenant_id="tenant-perf")
    duration_ms = (time.perf_counter() - t0) * 1000

    assert len(normalized) == 1000
    # Must process 1,000 elements in under 200ms
    assert duration_ms < 200.0, f"Normalization took too long: {duration_ms:.2f}ms"

