"""Module 11.3: Deterministic Constraint Extraction & Preservation Validator."""
import re
from typing import List, Tuple

from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    ExtractedEntityItem,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_plan_schema import (
    PreservedConstraints,
)


_NEGATION_RE = re.compile(r"\b(not|no|never|without|cannot|can't|won't|neither|nor|except|excluding)\b", re.IGNORECASE)
_CONDITION_RE = re.compile(r"\b(if|unless|when|provided\s+that|whether|exceeding|above|below|at\s+least|within)\b", re.IGNORECASE)
_COMPARISON_RE = re.compile(r"\b(compare|versus|vs\.?|difference|between|than)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\b")


class ConstraintValidator:
    """Extracts and validates numerical, date, negation, condition, comparison & ID constraints."""

    @staticmethod
    def extract_constraints(
        query: str,
        entities: List[ExtractedEntityItem],
    ) -> PreservedConstraints:
        dates = [e.original_value for e in entities if e.entity_type == "DATE"]
        emp_types = [e.normalized_value for e in entities if e.entity_type == "EMPLOYEE_TYPE"]
        locations = [e.original_value for e in entities if e.entity_type == "LOCATION"]
        exact_ids = [
            e.original_value
            for e in entities
            if e.entity_type in {"DOCUMENT_ID", "POLICY_ID", "EMPLOYEE_ID"}
        ]
        raw_nums = _NUMBER_RE.findall(query)
        numbers = [n for n in dict.fromkeys(raw_nums) if n not in dates]

        return PreservedConstraints(
            numbers=numbers,
            dates=list(dict.fromkeys(dates)),
            negations=list(dict.fromkeys(m.lower() for m in _NEGATION_RE.findall(query))),
            conditions=list(dict.fromkeys(m.lower() for m in _CONDITION_RE.findall(query))),
            comparisons=list(dict.fromkeys(m.lower() for m in _COMPARISON_RE.findall(query))),
            employee_types=list(dict.fromkeys(emp_types)),
            locations=list(dict.fromkeys(locations)),
            exact_identifiers=list(dict.fromkeys(exact_ids)),
        )

    @staticmethod
    def validate_single(
        *,
        transformed_text: str,
        constraints: PreservedConstraints,
        is_atomic_subquery: bool = False,
    ) -> Tuple[bool, List[str]]:
        """Validates constraint preservation on a transformed query."""
        reasons: List[str] = []
        t_low = transformed_text.lower()

        # Negations must NEVER be dropped or inverted
        for neg in constraints.negations:
            if not re.search(rf"\b{re.escape(neg)}\b", t_low):
                # Allow equivalent negation phrasing
                if not _NEGATION_RE.search(t_low):
                    reasons.append(f"Dropped negation constraint '{neg}'")
                    break

        if not is_atomic_subquery:
            for ident in constraints.exact_identifiers:
                if ident.lower() not in t_low:
                    reasons.append(f"Dropped exact identifier '{ident}'")

            for dt in constraints.dates:
                if dt.lower() not in t_low:
                    reasons.append(f"Dropped date constraint '{dt}'")

            for num in constraints.numbers:
                if num not in transformed_text:
                    reasons.append(f"Dropped numerical constraint '{num}'")

            for loc in constraints.locations:
                if loc.lower() not in t_low:
                    reasons.append(f"Dropped location '{loc}'")

            for et in constraints.employee_types:
                # accept permanent/full-time or contract/contractor variants
                if et == "contract" and "contract" not in t_low and "contingent" not in t_low:
                    reasons.append("Dropped employee type 'contract'")
                elif et == "permanent" and "permanent" not in t_low and "full-time" not in t_low and "fte" not in t_low:
                    reasons.append("Dropped employee type 'permanent'")

            for cond in constraints.conditions:
                if not _CONDITION_RE.search(t_low):
                    reasons.append(f"Dropped conditional constraint '{cond}'")
                    break

        return len(reasons) == 0, reasons
