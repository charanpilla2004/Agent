"""Geometric and coordinate calculations for document pages and bounding boxes."""
from typing import Any
from multi_agent_rag.shared.schemas.manifest import BoundingBox


def normalize_coordinates(
    bbox: tuple[float, float, float, float],
    page_width: float,
    page_height: float,
) -> BoundingBox:
    """Converts absolute point coordinates (x0, y0, x1, y1) to [0.0 - 1.0] normalized space."""
    if page_width <= 0 or page_height <= 0:
        return BoundingBox(x0=0.0, y0=0.0, x1=1.0, y1=1.0, coordinate_system="normalized")

    x0, y0, x1, y1 = bbox
    return BoundingBox(
        x0=max(0.0, min(1.0, x0 / page_width)),
        y0=max(0.0, min(1.0, y0 / page_height)),
        x1=max(0.0, min(1.0, x1 / page_width)),
        y1=max(0.0, min(1.0, y1 / page_height)),
        coordinate_system="normalized",
    )


def compute_iou(box1: BoundingBox, box2: BoundingBox) -> float:
    """Calculates Intersection-over-Union (IoU) between two bounding boxes."""
    x_left = max(box1.x0, box2.x0)
    y_top = max(box1.y0, box2.y0)
    x_right = min(box1.x1, box2.x1)
    y_bottom = min(box1.y1, box2.y1)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (box1.x1 - box1.x0) * (box1.y1 - box1.y0)
    box2_area = (box2.x1 - box2.x0) * (box2.y1 - box2.y0)

    union_area = box1_area + box2_area - intersection_area
    if union_area <= 0:
        return 0.0

    return intersection_area / union_area

