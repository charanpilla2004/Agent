"""Document layout analysis and multi-column reading flow reconstruction."""
from multi_agent_rag.shared.schemas.manifest import ElementReference


class LayoutProcessor:
    """Detects multi-column document layouts and orders elements logically."""

    @classmethod
    def reorder_elements_by_layout(cls, elements: list[ElementReference]) -> list[ElementReference]:
        """Orders elements by natural human reading order: column-aware, top-to-bottom."""
        if not elements:
            return []

        # Group elements by page
        pages: dict[int, list[ElementReference]] = {}
        for elem in elements:
            pages.setdefault(elem.page_number, []).append(elem)

        reordered: list[ElementReference] = []
        global_order = 0

        for page_num in sorted(pages.keys()):
            page_elems = pages[page_num]

            # Separate elements with bboxes from those without
            with_box = [e for e in page_elems if e.bounding_box is not None]
            without_box = [e for e in page_elems if e.bounding_box is None]

            # Sort with_box: check if 2-column layout (x0 > 0.5)
            # Two columns: column 0 (x0 < 0.5), column 1 (x0 >= 0.5)
            col_left = []
            col_right = []
            for e in with_box:
                if e.bounding_box.x0 < 0.48:
                    col_left.append(e)
                else:
                    col_right.append(e)

            # Check if this page exhibits dual-column structure
            if len(col_left) >= 2 and len(col_right) >= 2:
                col_left.sort(key=lambda item: item.bounding_box.y0)
                col_right.sort(key=lambda item: item.bounding_box.y0)
                sorted_page = col_left + col_right
            else:
                # Single column: sort by y0, then x0
                sorted_page = sorted(
                    with_box,
                    key=lambda item: (round(item.bounding_box.y0, 2), item.bounding_box.x0),
                )

            # Combine
            final_page_elems = sorted_page + without_box
            for elem in final_page_elems:
                global_order += 1
                elem.reading_order_index = global_order
                reordered.append(elem)

        return reordered

