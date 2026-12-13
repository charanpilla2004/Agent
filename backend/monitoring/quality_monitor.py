"""Quality monitor evaluating parsing completeness, density, and OCR reliability."""
from typing import Any
from multi_agent_rag.shared.schemas.manifest import ExtractionQualityMetrics, PageManifest


class QualityMonitor:
    """Evaluates the structural and textual quality of extracted documents."""

    @staticmethod
    def evaluate(
        pages: list[PageManifest],
        elements: list[Any],
        total_duration_ms: float,
    ) -> ExtractionQualityMetrics:
        """Computes comprehensive quality metrics from extracted elements and pages."""
        total_chars = sum(len(getattr(e, "text", "") or "") for e in elements)
        total_elements = len(elements)
        total_tables = sum(1 for e in elements if getattr(e, "element_type", None) == "table")
        total_images = sum(1 for e in elements if getattr(e, "element_type", None) == "image")
        total_formulas = sum(1 for e in elements if getattr(e, "element_type", None) == "formula")

        # Aggregate OCR confidence
        ocr_confidences: list[float] = [
            p.average_ocr_confidence
            for p in pages
            if p.average_ocr_confidence is not None
        ]
        avg_ocr = sum(ocr_confidences) / len(ocr_confidences) if ocr_confidences else 1.0

        warnings: list[str] = []
        if len(pages) > 0:
            char_density = total_chars / len(pages)
            if char_density < 50 and not total_images:
                warnings.append(f"Low text density detected ({char_density:.1f} chars/page). Scanned document may need higher OCR contrast.")

        if avg_ocr < 0.65:
            warnings.append(f"Average OCR confidence is low ({avg_ocr:.2f}). Text may contain artifacts.")

        estimated_tokens = int(total_chars / 4.0)

        return ExtractionQualityMetrics(
            ocr_confidence_score=round(avg_ocr, 3),
            extraction_duration_ms=round(total_duration_ms, 2),
            total_characters=total_chars,
            total_elements=total_elements,
            total_tables=total_tables,
            total_images=total_images,
            total_formulas=total_formulas,
            estimated_tokens=estimated_tokens,
            warnings=warnings,
        )

