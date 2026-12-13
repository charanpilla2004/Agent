"""Document classification and language detection service."""
from agents.agent_02_document_cleaning_enrichment.app.core.document_classifier import (
    DocumentClassifier,
)
from agents.agent_02_document_cleaning_enrichment.app.core.language_detector import (
    LanguageDetector,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
)


class ClassificationService:
    """Classifies document taxonomy, domain category, and primary language."""

    @classmethod
    def classify_document(cls, text: str) -> DocumentClassification:
        """Classifies the document content into domain and taxonomy types."""
        return DocumentClassifier.classify(text)

    @classmethod
    def detect_language(cls, text: str) -> tuple[str, float]:
        """Detects language code and confidence."""
        return LanguageDetector.detect(text)

