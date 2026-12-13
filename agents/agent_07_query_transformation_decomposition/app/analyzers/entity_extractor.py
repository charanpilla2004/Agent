"""Module 6.4: Enterprise Entity Extractor reusing Agent 02 NER + query-domain patterns."""
import re
from typing import Dict, List, Optional

from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    ExtractedEntityItem,
)

try:
    from multi_agent_rag.services.agent_02_document_cleaning_enrichment.app.core.entity_extractor import (
        EntityExtractor as Agent02EntityExtractor,
    )
except Exception:
    Agent02EntityExtractor = None


_BUILTIN_PATTERNS: Dict[str, tuple[re.Pattern[str], float]] = {
    "DOCUMENT_ID": (re.compile(r"\b(DOC-[A-Z0-9\-]+)\b"), 0.98),
    "POLICY_ID": (re.compile(r"\b(POL-[A-Z0-9\-]+|KB-[A-Z0-9\-]+)\b"), 0.98),
    "EMPLOYEE_ID": (re.compile(r"\b(EMP-[A-Z0-9\-]+|USER-[A-Z0-9\-]+)\b"), 0.98),
    "DATE": (
        re.compile(
            r"\b(20\d{2}|19\d{2}|Q[1-4]\s*20\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+20\d{2})\b",
            re.IGNORECASE,
        ),
        0.95,
    ),
    "MONETARY_VALUE": (re.compile(r"([$€£₹]\s?\d[\d,]*(?:\.\d{1,2})?(?:\s?[KMBkmb])?)"), 0.95),
    "DURATION_OR_QUANTITY": (re.compile(r"\b(\d+(?:\.\d+)?\s*(?:days?|weeks?|months?|years?|hours?|%))\b", re.IGNORECASE), 0.92),
    "EMPLOYEE_TYPE": (
        re.compile(r"\b(permanent|full[- ]?time|contract(?:or|ual)?|part[- ]?time|interns?|temporary|probation)\b", re.IGNORECASE),
        0.94,
    ),
    "DEPARTMENT": (
        re.compile(r"\b(HR|Human\s+Resources|Finance|Engineering|Legal|Sales|Marketing|Compliance|Operations|Procurement|IT)\b", re.IGNORECASE),
        0.88,
    ),
    "LOCATION": (
        re.compile(r"\b(USA|US|UK|India|Europe|EMEA|APAC|California|New\s+York|London|Bangalore|Hyderabad|Remote)\b", re.IGNORECASE),
        0.86,
    ),
}


class QueryEntityExtractor:
    """Extracts and normalizes enterprise & NER entities while keeping exact identifiers intact."""

    def __init__(self):
        self._agent02_ner = None
        if Agent02EntityExtractor is not None:
            try:
                self._agent02_ner = Agent02EntityExtractor()
            except Exception:
                self._agent02_ner = None

    def extract(
        self,
        query: str,
        custom_patterns: Optional[Dict[str, str]] = None,
    ) -> List[ExtractedEntityItem]:
        found: List[ExtractedEntityItem] = []
        seen: set[tuple[str, str]] = set()

        # 1. Exact IDs, Employee Types, Dates, Money, Departments, Locations
        for ent_type, (pat, conf) in _BUILTIN_PATTERNS.items():
            for m in pat.finditer(query):
                raw_val = m.group(1).strip()
                norm_val = self._normalize_value(ent_type, raw_val)
                key = (ent_type, norm_val.lower())
                if key not in seen:
                    seen.add(key)
                    found.append(
                        ExtractedEntityItem(
                            entity_type=ent_type,
                            original_value=raw_val,
                            normalized_value=norm_val,
                            confidence=conf,
                            source_method="deterministic_pattern",
                        )
                    )

        # 2. Custom configurable domain entity regexes
        if custom_patterns:
            for ent_type, regex_str in custom_patterns.items():
                try:
                    pat = re.compile(regex_str)
                    for m in pat.finditer(query):
                        raw_val = m.group(0).strip()
                        key = (ent_type.upper(), raw_val.lower())
                        if raw_val and key not in seen:
                            seen.add(key)
                            found.append(
                                ExtractedEntityItem(
                                    entity_type=ent_type.upper(),
                                    original_value=raw_val,
                                    normalized_value=raw_val,
                                    confidence=0.90,
                                    source_method="custom_config",
                                )
                            )
                except re.error:
                    continue

        # 3. Reuse Agent 02 hybrid spaCy + CustomEntityExtractor when available
        if self._agent02_ner is not None:
            try:
                ner_items = self._agent02_ner.extract_from_page(query, page_number=1)
                for item in ner_items:
                    etype = str(getattr(item.type, "value", item.type)).upper()
                    orig = str(item.text).strip()
                    norm = str(item.normalized_value or orig).strip()
                    key = (etype, norm.lower())
                    if orig and key not in seen:
                        seen.add(key)
                        found.append(
                            ExtractedEntityItem(
                                entity_type=etype,
                                original_value=orig,
                                normalized_value=norm,
                                confidence=round(float(item.confidence), 3),
                                source_method=str(item.extraction_method or "agent02_ner"),
                            )
                        )
            except Exception:
                pass

        return found

    @staticmethod
    def _normalize_value(ent_type: str, val: str) -> str:
        low = val.lower()
        if ent_type == "EMPLOYEE_TYPE":
            if low.startswith("contract"):
                return "contract"
            if "full" in low or low == "permanent":
                return "permanent"
        if ent_type == "DEPARTMENT":
            if low in {"hr", "human resources"}:
                return "HR"
        return val
