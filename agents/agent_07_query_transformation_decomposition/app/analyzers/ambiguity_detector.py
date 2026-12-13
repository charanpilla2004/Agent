"""Module 6.3: Query Ambiguity Detector & Clarification Question Generator."""
import re
from typing import List

from agents.agent_07_query_transformation_decomposition.app.schemas.input_schema import (
    ConversationContextInput,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.query_analysis_schema import (
    AmbiguityReport,
    ExtractedEntityItem,
)


_PRONOUN_RE = re.compile(r"\b(it|its|they|them|their|that|this|those|these)\b", re.IGNORECASE)
_AMBIGUOUS_ACRONYMS = {"SLA", "NDA", "PTO", "WFH", "SOP", "OKR", "KPI", "MFA", "FTE", "HR"}
_MISSING_PERIOD_RE = re.compile(r"\b(last\s+year|recently|previous\s+policy|old\s+rules|annual\s+results)\b", re.IGNORECASE)


class AmbiguityDetector:
    """Detects unresolved pronouns, missing subjects, acronyms, and time-period gaps."""

    @staticmethod
    def detect(
        *,
        query: str,
        entities: List[ExtractedEntityItem],
        conversation_context: ConversationContextInput,
    ) -> AmbiguityReport:
        issues: List[str] = []
        clarifications: List[str] = []
        has_history = bool(conversation_context.relevant_messages or conversation_context.active_topic)

        pronouns = list(dict.fromkeys(m.lower() for m in _PRONOUN_RE.findall(query)))
        if pronouns and not has_history:
            issues.append("unresolved_pronouns_without_history")
            clarifications.append(f"What does '{pronouns[0]}' refer to in your question?")

        words = query.strip().split()
        if len(words) <= 2 and not entities:
            issues.append("missing_subject_or_underspecified")
            clarifications.append("Could you specify the document, policy, or topic you are asking about?")

        found_acronyms = [
            tok for tok in re.findall(r"\b[A-Z]{2,5}\b", query) if tok in _AMBIGUOUS_ACRONYMS
        ]
        # Bare single acronym queries like "What is SLA?" are ambiguous without domain anchor
        if found_acronyms and len(words) <= 5:
            issues.append("underspecified_acronym")
            clarifications.append(f"Which department or document context do you mean by {found_acronyms[0]}?")

        has_explicit_date = any(e.entity_type == "DATE" for e in entities)
        missing_period = bool(_MISSING_PERIOD_RE.search(query) and not has_explicit_date)
        if missing_period:
            issues.append("missing_explicit_time_period")
            clarifications.append("Which specific year or effective period are you asking about?")

        if "unresolved_pronouns_without_history" in issues or "missing_subject_or_underspecified" in issues:
            level = "high"
            is_amb = True
        elif issues:
            level = "medium"
            is_amb = True
        else:
            level = "low"
            is_amb = False

        return AmbiguityReport(
            is_ambiguous=is_amb,
            ambiguity_level=level,
            detected_issues=issues,
            ambiguous_pronouns=pronouns,
            ambiguous_acronyms=found_acronyms,
            missing_time_period=missing_period,
            clarification_questions=clarifications,
        )
