"""Diagram and architecture schematic interpretation processor."""
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.schemas.image_schema import (
    ExtractedImage,
    ImageClassification,
)


class DiagramProcessor:
    """Interprets flowcharts, block diagrams, and system architectures."""

    DIAGRAM_KEYWORDS = {"flowchart", "workflow", "architecture", "sequence", "pipeline", "schema", "diagram"}

    @classmethod
    def analyze_diagram(cls, image_elem: ExtractedImage, surrounding_text: str | None = None) -> dict[str, Any]:
        """Classifies diagrams and extracts semantic annotations."""
        text_to_check = f"{image_elem.caption or ''} {surrounding_text or ''}".lower()
        is_diagram = any(k in text_to_check for k in cls.DIAGRAM_KEYWORDS)

        diagram_type = "generic_diagram"
        if "flowchart" in text_to_check or "workflow" in text_to_check:
            diagram_type = "flowchart"
            image_elem.classification = ImageClassification.FLOWCHART
        elif "architecture" in text_to_check:
            diagram_type = "system_architecture"
            image_elem.classification = ImageClassification.DIAGRAM
        elif is_diagram:
            image_elem.classification = ImageClassification.DIAGRAM

        return {
            "image_id": image_elem.image_id,
            "is_diagram": is_diagram,
            "diagram_type": diagram_type,
        }

