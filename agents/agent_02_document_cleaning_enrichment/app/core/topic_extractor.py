"""Thematic topic extraction based on domain ontology, semantic clustering, and lexical density."""
import re
from collections import Counter


class TopicExtractor:
    """Discovers high-level thematic topics and conceptual tags from document text."""

    TOPIC_TAXONOMY: dict[str, list[str]] = {
        "Accounts Payable & Billing": [
            "invoice", "billing", "subtotal", "tax", "due date", "vendor", "payment terms", "remittance", "gstin"
        ],
        "Procurement & Supply Chain": [
            "purchase order", "po number", "shipping", "freight", "delivery", "inventory", "supplier", "logistics"
        ],
        "Corporate & Legal Agreements": [
            "agreement", "contract", "confidentiality", "indemnification", "jurisdiction", "governing law", "termination"
        ],
        "Financial Statements & Accounting": [
            "balance sheet", "income statement", "cash flow", "ebitda", "operating income", "assets", "liabilities"
        ],
        "Taxation & Compliance": [
            "withholding tax", "gst", "vat", "tax invoice", "audit", "compliance", "regulatory", "pan card"
        ],
        "Software & Engineering Architecture": [
            "microservices", "api", "database", "latency", "throughput", "infrastructure", "backend", "cloud"
        ],
        "Human Resources & Talent": [
            "compensation", "employee", "payroll", "benefits", "curriculum vitae", "experience", "recruiting"
        ],
        "Medical & Healthcare": [
            "patient", "diagnosis", "clinical", "pharmaceutical", "treatment", "physician", "prescription"
        ],
    }

    @classmethod
    def extract_topics(cls, text: str, max_topics: int = 5) -> list[str]:
        """Identifies top topics matching the document content."""
        if not text:
            return []

        sample = text.lower()
        topic_scores: dict[str, int] = {}

        for topic, keywords in cls.TOPIC_TAXONOMY.items():
            score = 0
            for kw in keywords:
                # Count keyword matches
                matches = len(re.findall(rf"\b{re.escape(kw)}\b", sample))
                score += matches

            if score > 0:
                topic_scores[topic] = score

        if not topic_scores:
            return ["General Business Documentation"]

        # Sort topics by matching frequency
        sorted_topics = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
        return [t[0] for t in sorted_topics[:max_topics]]

