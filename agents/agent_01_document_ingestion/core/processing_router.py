"""Intelligent pipeline router selecting extraction strategy."""
from multi_agent_rag.services.agent_01_document_ingestion.app.core.document_analyzer import (
    DocumentAnalysisSummary,
)
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.shared.common.constants import PipelineType


class ProcessingRouter:
    """Routes documents to optimal processing pipeline based on structural analysis."""

    @classmethod
    def select_pipeline(cls, summary: DocumentAnalysisSummary) -> PipelineType:
        """Determines pipeline type from document analysis summary."""
        mime = summary.mime_type.lower()

        if mime == "application/pdf":
            if summary.is_fully_scanned:
                logger.info("Routing PDF to SCANNED_PDF pipeline (full OCR required)")
                return PipelineType.SCANNED_PDF
            elif summary.is_fully_digital:
                logger.info("Routing PDF to DIGITAL_PDF pipeline (native layout extraction)")
                return PipelineType.DIGITAL_PDF
            else:
                logger.info("Routing PDF to MIXED_PDF pipeline (hybrid native + selective OCR)")
                return PipelineType.MIXED_PDF

        elif mime.startswith("image/"):
            logger.info("Routing image to IMAGE_ONLY pipeline")
            return PipelineType.IMAGE_ONLY

        elif "wordprocessingml" in mime or mime == "application/msword":
            logger.info("Routing document to OFFICE_DOCUMENT pipeline (Word doc)")
            return PipelineType.OFFICE_DOCUMENT

        elif "presentationml" in mime or mime == "application/vnd.ms-powerpoint":
            logger.info("Routing document to OFFICE_DOCUMENT pipeline (PowerPoint)")
            return PipelineType.OFFICE_DOCUMENT

        elif "spreadsheetml" in mime or mime == "application/vnd.ms-excel" or mime == "text/csv":
            logger.info("Routing spreadsheet to SPREADSHEET pipeline")
            return PipelineType.SPREADSHEET

        elif mime in {"text/html", "text/plain"}:
            logger.info("Routing text to STRUCTURED_TEXT pipeline")
            return PipelineType.STRUCTURED_TEXT

        logger.warning("Unrecognized document profile; falling back to FALLBACK pipeline")
        return PipelineType.FALLBACK

