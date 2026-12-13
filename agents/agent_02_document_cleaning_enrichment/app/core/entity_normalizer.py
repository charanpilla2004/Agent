"""Normalization of extracted entity values into standard machine-readable forms."""
from datetime import datetime
import re
from typing import Any, Optional
from agents.agent_02_document_cleaning_enrichment.app.schemas.entity_schema import (
    EntityCategory,
    ExtractedEntity,
)


class EntityNormalizer:
    """Normalizes raw surface entity strings into canonical ISO/standard representations."""

    MONTH_MAP = {
        "january": "01", "jan": "01",
        "february": "02", "feb": "02",
        "march": "03", "mar": "03",
        "april": "04", "apr": "04",
        "may": "05",
        "june": "06", "jun": "06",
        "july": "07", "jul": "07",
        "august": "08", "aug": "08",
        "september": "09", "sep": "09", "sept": "09",
        "october": "10", "oct": "10",
        "november": "11", "nov": "11",
        "december": "12", "dec": "12",
    }

    CURRENCY_SYMBOLS = {
        "₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR",
        "$": "USD", "usd": "USD",
        "€": "EUR", "eur": "EUR",
        "£": "GBP", "gbp": "GBP",
    }

    @classmethod
    def normalize_entity(cls, entity: ExtractedEntity) -> ExtractedEntity:
        """Enriches an ExtractedEntity with its normalized_value."""
        cat = entity.type
        raw = entity.text.strip()

        if cat == EntityCategory.DATE:
            norm = cls.normalize_date(raw)
            if norm:
                entity.normalized_value = norm
        elif cat == EntityCategory.MONEY:
            norm = cls.normalize_money(raw)
            if norm:
                entity.normalized_value = norm
        elif cat == EntityCategory.PHONE:
            norm = re.sub(r"[^\d+]", "", raw)
            entity.normalized_value = norm
        elif cat == EntityCategory.ORGANIZATION:
            entity.normalized_value = " ".join(raw.split())
        elif cat in (EntityCategory.INVOICE_NUMBER, EntityCategory.PURCHASE_ORDER, EntityCategory.TAX_ID):
            entity.normalized_value = raw.upper()

        return entity

    @classmethod
    def normalize_date(cls, text: str) -> Optional[str]:
        """Normalizes date strings to ISO-8601 YYYY-MM-DD."""
        text = text.strip()

        # Check ISO format: YYYY-MM-DD
        iso_m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", text)
        if iso_m:
            return text

        # Check '12 November 2026' or '12 Nov 2026'
        m1 = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", text)
        if m1:
            day, month_str, year = m1.groups()
            month = cls.MONTH_MAP.get(month_str.lower())
            if month:
                return f"{year}-{month}-{int(day):02d}"

        # Check 'November 12, 2026'
        m2 = re.search(r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", text)
        if m2:
            month_str, day, year = m2.groups()
            month = cls.MONTH_MAP.get(month_str.lower())
            if month:
                return f"{year}-{month}-{int(day):02d}"

        # Check DD/MM/YYYY or DD-MM-YYYY
        m3 = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text)
        if m3:
            p1, p2, year = m3.groups()
            return f"{year}-{int(p2):02d}-{int(p1):02d}"

        return None

    @classmethod
    def normalize_money(cls, text: str) -> Optional[str]:
        """Normalizes monetary amount to standard decimal string with currency code."""
        text = text.strip()

        # Find currency prefix/suffix
        currency = "INR"  # Default fallback
        for sym, code in cls.CURRENCY_SYMBOLS.items():
            if re.search(rf"\b{re.escape(sym)}\b", text, re.IGNORECASE) or sym in text:
                currency = code
                break

        # Extract numerical portion
        num_m = re.search(r"(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)", text)
        if num_m:
            num_str = num_m.group(1).replace(",", "")
            try:
                val = float(num_str)
                return f"{val:.2f} {currency}"
            except ValueError:
                pass

        return None

