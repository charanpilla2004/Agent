"""Hybrid document type and domain classifier."""
import re
from typing import Any, Optional
from agents.agent_02_document_cleaning_enrichment.app.core.language_detector import (
    LanguageDetector,
)
from agents.agent_02_document_cleaning_enrichment.app.schemas.metadata_schema import (
    DocumentClassification,
)


class DocumentClassifier:
    """Classifies document type and business domain using rule indicators and terminology density."""

    INDICATORS: dict[str, dict[str, Any]] = {
        "INVOICE": {
            "patterns": [
                r"\binvoice\s*(?:no|number|#)?\b",
                r"\bbill\s*to\b",
                r"\bgst(?:in)?\b",
                r"\btax\s*invoice\b",
                r"\bdue\s*date\b",
                r"\bsubtotal\b",
                r"\btotal\s*amount\b",
            ],
            "domain": "FINANCE",
            "weight": 1.2,
        },
        "PURCHASE_ORDER": {
            "patterns": [
                r"\bpurchase\s*order\b",
                r"\bpo\s*number\b",
                r"\bvendor\b",
                r"\bshipping\s*address\b",
            ],
            "domain": "FINANCE",
            "weight": 1.1,
        },
        "BANK_STATEMENT": {
            "patterns": [
                r"\bbank\s*statement\b",
                r"\baccount\s*number\b",
                r"\bopening\s*balance\b",
                r"\bclosing\s*balance\b",
                r"\bstatement\s*period\b",
                r"\btransaction\s*history\b",
            ],
            "domain": "FINANCE",
            "weight": 1.1,
        },
        "FINANCIAL_REPORT": {
            "patterns": [
                r"\bbalance\s*sheet\b",
                r"\bfinancial\s*(?:report|statements|performance)\b",
                r"\bincome\s*statement\b",
                r"\bcash\s*flow\b",
                r"\brevenue\b",
                r"\boperating\s*(?:income|margin)\b",
                r"\bebitda\b",
            ],
            "domain": "FINANCE",
            "weight": 1.0,
        },
        "CONTRACT": {
            "patterns": [
                r"\bagreement\b",
                r"\bterms\s*and\s*conditions\b",
                r"\bparty\s*of\s*the\s*first\s*part\b",
                r"\bindemnif(?:y|ication)\b",
                r"\bgoverning\s*law\b",
                r"\bjurisdiction\b",
                r"\bnon-disclosure\b",
                r"\bnda\b",
            ],
            "domain": "LEGAL",
            "weight": 1.1,
        },
        "TECHNICAL_SPEC": {
            "patterns": [
                r"\barchitecture\b",
                r"\bapi\s*(?:endpoint|specification)\b",
                r"\bsdk\b",
                r"\bdatabase\s*schema\b",
                r"\bmicroservices\b",
                r"\blatency\b",
                r"\bthroughput\b",
            ],
            "domain": "ENGINEERING",
            "weight": 1.0,
        },
        "POLICY": {
            "patterns": [
                r"\bpolicy\b",
                r"\bcompliance\b",
                r"\bregulation\b",
                r"\bstandard\s*operating\s*procedure\b",
                r"\bsop\b",
                r"\bguidelines\b",
            ],
            "domain": "LEGAL",
            "weight": 1.0,
        },
        "RESEARCH_PAPER": {
            "patterns": [
                r"\babstract\b",
                r"\bmethodology\b",
                r"\brelated\s*work\b",
                r"\bexperimental\s*results\b",
                r"\bconclusion\b",
                r"\breferences\b",
            ],
            "domain": "ACADEMIC",
            "weight": 1.0,
        },
        "RESUME": {
            "patterns": [
                r"\bcurriculum\s*vitae\b",
                r"\bresume\b",
                r"\bwork\s*experience\b",
                r"\beducation\b",
                r"\bskills\b",
                r"\bcertifications\b",
            ],
            "domain": "HUMAN_RESOURCES",
            "weight": 1.2,
        },
    }

    @classmethod
    def classify(cls, text: str) -> DocumentClassification:
        """Classifies text into a DocumentClassification schema."""
        if not text or len(text.strip()) == 0:
            return DocumentClassification(
                document_type="GENERAL",
                domain="GENERAL",
                confidence=0.50,
                language="en",
                language_confidence=0.50,
            )

        lang_code, lang_conf = LanguageDetector.detect(text)
        sample = text[:8000].lower()

        scores: dict[str, float] = {}

        for doc_type, config in cls.INDICATORS.items():
            match_count = 0
            for pattern in config["patterns"]:
                matches = len(re.findall(pattern, sample))
                match_count += matches

            if match_count > 0:
                score = match_count * config["weight"]
                scores[doc_type] = score

        if not scores:
            return DocumentClassification(
                document_type="GENERAL",
                domain="GENERAL",
                confidence=0.60,
                language=lang_code,
                language_confidence=lang_conf,
            )

        best_type = max(scores, key=scores.get)
        raw_score = scores[best_type]
        confidence = min(0.99, max(0.65, 0.60 + (raw_score * 0.05)))
        domain = cls.INDICATORS[best_type]["domain"]

        return DocumentClassification(
            document_type=best_type,
            domain=domain,
            confidence=round(confidence, 2),
            language=lang_code,
            language_confidence=lang_conf,
        )

