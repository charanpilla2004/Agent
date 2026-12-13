"""Builds parent-child hierarchical tree connecting headings and body elements."""
from multi_agent_rag.shared.common.constants import ContentElementType
from multi_agent_rag.shared.schemas.manifest import ElementReference


class HierarchyBuilder:
    """Connects sections, titles, and paragraphs into a hierarchical outline."""

    @classmethod
    def build_hierarchy(cls, elements: list[ElementReference]) -> list[ElementReference]:
        """Assigns parent_element_id and levels based on document outline."""
        heading_stack: list[ElementReference] = []  # Stack of active headings

        for elem in elements:
            if elem.element_type in (ContentElementType.TITLE, ContentElementType.HEADER):
                elem.level = 1
                heading_stack = [elem]
                elem.parent_element_id = None
            elif elem.element_type == ContentElementType.SECTION_HEADING:
                current_level = elem.level if elem.level > 0 else 2
                elem.level = current_level

                # Pop headings of equal or deeper level
                while heading_stack and heading_stack[-1].level >= current_level:
                    heading_stack.pop()

                if heading_stack:
                    elem.parent_element_id = heading_stack[-1].element_id
                else:
                    elem.parent_element_id = None

                heading_stack.append(elem)
            else:
                # Body elements (paragraphs, tables, images, formulas)
                if heading_stack:
                    elem.parent_element_id = heading_stack[-1].element_id
                    elem.level = heading_stack[-1].level + 1
                else:
                    elem.parent_element_id = None
                    elem.level = 0

        return elements

