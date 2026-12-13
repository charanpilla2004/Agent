"""Common system constants across agents."""
from enum import Enum


class DocumentStatus(str, Enum):
    RECEIVED = "received"
    VALIDATING = "validating"
    VALIDATED = "validated"
    ANALYZING = "analyzing"
    ROUTED = "routed"
    EXTRACTING = "extracting"
    TRANSFORMING = "transforming"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"


class ProcessingStage(str, Enum):
    INGESTION = "ingestion"
    VALIDATION = "validation"
    ANALYSIS = "analysis"
    ROUTING = "routing"
    EXTRACTION = "extraction"
    OCR = "ocr"
    TABLE_PARSING = "table_parsing"
    IMAGE_PARSING = "image_parsing"
    TRANSFORMATION = "transformation"
    MANIFEST_GENERATION = "manifest_generation"
    STORAGE = "storage"


class PipelineType(str, Enum):
    DIGITAL_PDF = "digital_pdf"
    SCANNED_PDF = "scanned_pdf"
    MIXED_PDF = "mixed_pdf"
    OFFICE_DOCUMENT = "office_document"
    IMAGE_ONLY = "image_only"
    SPREADSHEET = "spreadsheet"
    STRUCTURED_TEXT = "structured_text"
    FALLBACK = "fallback"


class ContentElementType(str, Enum):
    TITLE = "title"
    HEADER = "header"
    SECTION_HEADING = "section_heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    IMAGE = "image"
    CHART = "chart"
    DIAGRAM = "diagram"
    FORMULA = "formula"
    FOOTNOTE = "footnote"
    CAPTION = "caption"
    CODE_BLOCK = "code_block"

