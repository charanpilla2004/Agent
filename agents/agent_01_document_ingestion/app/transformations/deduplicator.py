"""Detects and removes identical duplicate element text blocks."""
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import ElementReference


class Deduplicator:
    """Removes identical adjacent or redundant duplicate elements."""

    @classmethod
    def deduplicate(cls, elements: list[ElementReference]) -> list[ElementReference]:
        """Filters out consecutive duplicate paragraphs and empty textual items."""
        deduped: list[ElementReference] = []
        last_seen_text = ""

        for elem in elements:
            # Preserve non-text elements (images)
            if elem.element_type == ContentElementType.IMAGE:
                deduped.append(elem)
                continue

            clean_text = elem.text.strip()
            if not clean_text:
                continue

            # Skip consecutive identical duplicate text on same page
            if clean_text == last_seen_text and deduped and deduped[-1].page_number == elem.page_number:
                continue

            deduped.append(elem)
            last_seen_text = clean_text

        return deduped

