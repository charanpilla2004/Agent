"""Validates structural consistency and bounds of extracted elements and pages."""
from multi_agent_rag.shared.common.errors import ValidationError
from multi_agent_rag.shared.schemas.manifest import ElementReference, PageManifest


class ExtractionValidator:
    """Validates elements, page numbers, and geometry prior to downstream delivery."""

    @classmethod
    def validate(cls, pages: list[PageManifest], elements: list[ElementReference]) -> None:
        """Raises ValidationError if extracted contents violate structural invariants."""
        if not pages:
            raise ValidationError("Extraction produced 0 pages.")

        page_numbers = {p.page_number for p in pages}

        for elem in elements:
            # Check page reference validity
            if elem.page_number not in page_numbers:
                raise ValidationError(
                    f"Element {elem.element_id} references nonexistent page {elem.page_number}"
                )

            # Check bbox normalized bounds
            if elem.bounding_box and elem.bounding_box.coordinate_system == "normalized":
                bbox = elem.bounding_box
                if not (0.0 <= bbox.x0 <= 1.0 and 0.0 <= bbox.y0 <= 1.0):
                    # Clamp rather than fail
                    bbox.x0 = max(0.0, min(1.0, bbox.x0))
                    bbox.y0 = max(0.0, min(1.0, bbox.y0))
                if not (0.0 <= bbox.x1 <= 1.0 and 0.0 <= bbox.y1 <= 1.0):
                    bbox.x1 = max(0.0, min(1.0, bbox.x1))
                    bbox.y1 = max(0.0, min(1.0, bbox.y1))

            # Reading order index sanity
            if elem.reading_order_index < 1:
                raise ValidationError(
                    f"Element {elem.element_id} has invalid non-positive reading order {elem.reading_order_index}"
                )

