"""Chart identification and semantic interpretation processor."""
from typing import Any
from PIL import Image
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.image_schema import (
    ExtractedImage,
    ImageClassification,
)


class ChartProcessor:
    """Interprets charts and graphs from visual document elements."""

    CHART_KEYWORDS = {"chart", "graph", "plot", "figure", "bar", "distribution", "trend", "variance", "percentage"}

    @classmethod
    def analyze_chart(cls, image_elem: ExtractedImage, surrounding_text: str | None = None) -> dict[str, Any]:
        """Classifies chart type and correlates with surrounding caption or text."""
        chart_type = "generic_chart"
        detected_caption = image_elem.caption or ""

        text_to_check = f"{detected_caption} {surrounding_text or ''}".lower()

        if "bar" in text_to_check:
            chart_type = "bar_chart"
        elif "pie" in text_to_check:
            chart_type = "pie_chart"
        elif "line" in text_to_check or "trend" in text_to_check:
            chart_type = "line_chart"
        elif "scatter" in text_to_check:
            chart_type = "scatter_plot"

        is_chart = any(k in text_to_check for k in cls.CHART_KEYWORDS)
        if is_chart:
            image_elem.classification = ImageClassification.CHART

        return {
            "image_id": image_elem.image_id,
            "is_chart": is_chart,
            "chart_type": chart_type,
            "caption": detected_caption,
        }

