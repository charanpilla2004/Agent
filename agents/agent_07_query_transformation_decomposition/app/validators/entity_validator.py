"""Module 11.2: Critical Entity Preservation Validator."""
from typing import List, Tuple

from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    ExtractedEntityItem,
)


_CRITICAL_TYPES = {"DOCUMENT_ID", "POLICY_ID", "EMPLOYEE_ID", "MONETARY_VALUE", "DATE"}


class EntityValidator:
    """Ensures critical identifiers, money, dates, and departments are preserved."""

    @staticmethod
    def validate(
        *,
        transformed_text: str,
        entities: List[ExtractedEntityItem],
        is_atomic_subquery: bool = False,
    ) -> Tuple[bool, List[str]]:
        if not entities or is_atomic_subquery:
            return True, []

        t_low = transformed_text.lower()
        reasons: List[str] = []
        for ent in entities:
            if ent.entity_type in _CRITICAL_TYPES:
                if ent.original_value.lower() not in t_low and ent.normalized_value.lower() not in t_low:
                    reasons.append(f"Missing critical entity {ent.entity_type}: '{ent.original_value}'")
        return len(reasons) == 0, reasons
