"""Configurable Exact Identifier, Code & Legal Clause Extractor."""
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple

from agents.agent_09_sparse_retrieval.app.core.config import settings
from agents.agent_09_sparse_retrieval.app.core.constants import IdentifierType

# Preserve exact padding & separators (EMP-001 != EMP-1, 7.2 != 7.20 != 7.2.1)
_BUILTIN_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (IdentifierType.GSTIN.value, re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")),
    (IdentifierType.PAN.value, re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    (IdentifierType.INVOICE_ID.value, re.compile(r"\bINV[-_/]\d{2,4}[-_/]\d{2,8}\b", re.IGNORECASE)),
    (IdentifierType.EMPLOYEE_ID.value, re.compile(r"\bEMP[-_/]\d{1,8}\b", re.IGNORECASE)),
    (IdentifierType.PRODUCT_SKU.value, re.compile(r"\b(?:SKU|PRD)[-_/](?:[A-Z0-9]+[-_/])*[A-Z0-9]+\b", re.IGNORECASE)),
    (IdentifierType.API_ENDPOINT.value, re.compile(r"(?<![\w.])/(?:api|v\d+)(?:/[A-Za-z0-9_\-\{\}:]+)+")),
    (IdentifierType.SOFTWARE_VERSION.value, re.compile(r"\bv\d+\.\d+(?:\.\d+)*(?:-[A-Za-z0-9.]+)?\b", re.IGNORECASE)),
    (
        IdentifierType.LEGAL_CLAUSE.value,
        re.compile(
            r"(?:(?:clause|section|sec\.?|art\.?|article)\s+)?(\d+(?:\.\d+)+(?:\([a-zA-Z0-9]+\))*|\d+\([a-zA-Z0-9]+\))",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class ExtractedIdentifier:
    identifier_type: str
    original: str
    normalized: str
    parent_clause: Optional[str] = None
    ocr_variants: List[str] = field(default_factory=list)


class IdentifierExtractor:
    """Detects codes, clauses, IDs, SKUs & endpoints while preventing silent value mutation."""

    @staticmethod
    def stitch_split_identifiers(text: str) -> str:
        """Rejoins identifiers split across line breaks such as 'EMP-\\n1024'."""
        if not text:
            return ""
        return re.sub(r"([A-Za-z0-9]{2,}[-_/])\s*\n+\s*([A-Za-z0-9]+)", r"\1\2", text)

    @staticmethod
    def build_ocr_variants(code: str) -> List[str]:
        """Generates bounded OCR confusion variants (O<->0, I<->1) strictly for secondary lookup only."""
        # Do not alter dotted clauses or slash-separated URL paths
        if "." in code or "/" in code:
            return []
        variants: set[str] = set()
        if "0" in code:
            variants.add(code.replace("0", "O"))
        if "O" in code.upper():
            variants.add(re.sub(r"(?<=[-_A-Z0-9])O(?=[-_A-Z0-9]|$)", "0", code, flags=re.IGNORECASE))
        if "1" in code:
            variants.add(code.replace("1", "I"))
        if "I" in code.upper():
            # Only swap digits-adjacent I in numeric segments after hyphen/underscore
            parts = re.split(r"([-_/])", code)
            if len(parts) >= 3:
                swapped = "".join(
                    p.replace("I", "1").replace("i", "1") if i >= 2 and any(c.isdigit() for c in p) else p
                    for i, p in enumerate(parts)
                )
                if swapped != code:
                    variants.add(swapped)
        variants.discard(code)
        return sorted(variants)

    @classmethod
    def extract(
        cls,
        text: str,
        *,
        custom_patterns: Optional[Dict[str, str]] = None,
    ) -> List[ExtractedIdentifier]:
        if not text:
            return []

        stitched = cls.stitch_split_identifiers(text)
        patterns = list(_BUILTIN_PATTERNS)

        merged_custom = {**settings.CUSTOM_IDENTIFIER_PATTERNS, **(custom_patterns or {})}
        for cname, regex_str in merged_custom.items():
            try:
                patterns.append((cname, re.compile(regex_str)))
            except re.error:
                continue

        found: Dict[Tuple[str, str], ExtractedIdentifier] = {}
        for id_type, pat in patterns:
            for match in pat.finditer(stitched):
                if id_type == IdentifierType.LEGAL_CLAUSE.value and match.lastindex:
                    orig = match.group(1).strip()
                    # Avoid mistaking version v1.0 / invoice dates / decimal prices ($10.50) as legal clauses
                    start_pos = match.start(1)
                    prefix = stitched[max(0, start_pos - 2) : start_pos]
                    if prefix.endswith(("v", "V", "$", "₹", "€", "£")):
                        continue
                else:
                    orig = match.group(0).strip()

                if not orig:
                    continue

                if id_type in (IdentifierType.API_ENDPOINT.value, IdentifierType.LEGAL_CLAUSE.value):
                    norm = orig
                else:
                    norm = orig.upper()

                parent_clause: Optional[str] = None
                if id_type == IdentifierType.LEGAL_CLAUSE.value:
                    if "(" in orig:
                        parent_clause = orig.split("(", 1)[0]
                    elif orig.count(".") >= 2:
                        parent_clause = orig.rsplit(".", 1)[0]

                ocr_vars = (
                    cls.build_ocr_variants(norm)
                    if id_type in (IdentifierType.EMPLOYEE_ID.value, IdentifierType.INVOICE_ID.value, IdentifierType.PRODUCT_SKU.value)
                    else []
                )

                key = (id_type, orig)
                if key not in found:
                    found[key] = ExtractedIdentifier(
                        identifier_type=id_type,
                        original=orig,
                        normalized=norm,
                        parent_clause=parent_clause,
                        ocr_variants=ocr_vars,
                    )

        return list(found.values())
