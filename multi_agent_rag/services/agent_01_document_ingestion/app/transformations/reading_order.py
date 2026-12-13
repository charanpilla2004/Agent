"""Reconstructs and verifies reading order sequence across document elements."""
from multi_agent_rag.shared.schemas.manifest import ElementReference


class ReadingOrderResolver:
    """Ensures deterministic, contiguous reading order sequence across all pages."""

    @staticmethod
    def resolve(elements: list[ElementReference]) -> list[ElementReference]:
        """Assigns 1-indexed strictly monotonic reading order."""
        sorted_elements = sorted(
            elements,
            key=lambda e: (e.page_number, e.reading_order_index),
        )

        for idx, elem in enumerate(sorted_elements, start=1):
            elem.reading_order_index = idx

        return sorted_elements

