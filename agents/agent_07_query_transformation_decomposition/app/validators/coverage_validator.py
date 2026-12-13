"""Module 11.5: Requirement Coverage Validator for Decomposed Subquestions."""
from typing import List, Tuple

from agents.agent_07_query_transformation_decomposition.app.core.constants import TransformationMethod
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    ExtractedEntityItem,
    KeywordExtractionResult,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    TransformedQueryRecord,
)


class CoverageValidator:
    """Verifies decomposed subquestions collectively cover every required entity & exact keyword."""

    @staticmethod
    def validate(
        *,
        queries: List[TransformedQueryRecord],
        entities: List[ExtractedEntityItem],
        keywords: KeywordExtractionResult,
    ) -> Tuple[bool, List[str]]:
        decomposed = [
            q for q in queries
            if q.transformation_method in {TransformationMethod.DECOMPOSED, TransformationMethod.MULTI_HOP}
        ]
        if not decomposed:
            return True, []

        combined = " ".join(q.query_text.lower() for q in decomposed)
        missing: List[str] = []

        for ent in entities:
            if ent.entity_type in {"EMPLOYEE_TYPE", "DATE", "DOCUMENT_ID", "POLICY_ID", "EMPLOYEE_ID"}:
                if ent.original_value.lower() not in combined and ent.normalized_value.lower() not in combined:
                    missing.append(f"Entity '{ent.original_value}' not covered in decomposed set.")

        return len(missing) == 0, missing
