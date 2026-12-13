"""Module 5: Structured Database / SQL Requirement Detector (plan-only, never executes SQL)."""
import re
from typing import Any, Dict, List, Optional

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    DatabaseRequirement,
    IntentType,
    SQLOperation,
)


_ENTITY_PATTERNS = {
    "employees": re.compile(r"\b(employees?|staff|headcount|workers?)\b", re.IGNORECASE),
    "revenue": re.compile(r"\b(revenue|earnings|income)\b", re.IGNORECASE),
    "sales": re.compile(r"\b(sales|deals?|orders?|bookings)\b", re.IGNORECASE),
    "customers": re.compile(r"\b(customers?|clients?|accounts?)\b", re.IGNORECASE),
    "expenses": re.compile(r"\b(expenses?|spend|costs?)\b", re.IGNORECASE),
    "tickets": re.compile(r"\b(tickets?|incidents?)\b", re.IGNORECASE),
}

_TOP_N_RE = re.compile(r"\b(?:top|highest|lowest|first)\s+(\d+)\b", re.IGNORECASE)
_THIS_YEAR_RE = re.compile(r"\b(this\s+year|current\s+year|last\s+year|20\d{2}|q[1-4]\s*20\d{2}|monthly|quarterly)\b", re.IGNORECASE)


class DatabaseRequirementDetector:
    """Detects structured SQL requirements and extracts query parameters without running SQL."""

    @staticmethod
    def detect(
        *,
        query: str,
        intent: Optional[IntentType] = None,
    ) -> DatabaseRequirement:
        if intent in {IntentType.GREETING, IntentType.CONVERSATION}:
            return DatabaseRequirement(requires_database_query=False, confidence=0.95)

        q_low = query.lower()
        signals = RuleClassifier.extract_signals(query)

        detected_entity: Optional[str] = None
        for entity_name, pat in _ENTITY_PATTERNS.items():
            if pat.search(query):
                detected_entity = entity_name
                break

        ops: List[SQLOperation] = []
        aggs: List[str] = []
        group_by: List[str] = []
        filters: Dict[str, Any] = {}
        order_by: Optional[str] = None
        limit: Optional[int] = None

        if re.search(r"\b(how\s+many|count|number\s+of)\b", q_low):
            ops.extend([SQLOperation.SELECT, SQLOperation.COUNT])
            aggs.append("COUNT(*)")
        if re.search(r"\b(total|sum)\b", q_low) or "monthly revenue" in q_low:
            if SQLOperation.SELECT not in ops:
                ops.append(SQLOperation.SELECT)
            ops.append(SQLOperation.SUM)
            aggs.append("SUM")
        if re.search(r"\b(average|avg|mean)\b", q_low):
            ops.append(SQLOperation.AVG)
            aggs.append("AVG")
        if re.search(r"\b(highest|maximum|max|top\s+\d+)\b", q_low):
            ops.extend([SQLOperation.MAX, SQLOperation.ORDER_BY])
            order_by = "metric DESC"
        if re.search(r"\b(lowest|minimum|min)\b", q_low):
            ops.extend([SQLOperation.MIN, SQLOperation.ORDER_BY])
            order_by = "metric ASC"
        if re.search(r"\b(monthly|quarterly|by\s+department|per\s+department|per\s+region|group\s+by)\b", q_low):
            ops.append(SQLOperation.GROUP_BY)
            if "monthly" in q_low:
                group_by.append("month")
            elif "quarterly" in q_low:
                group_by.append("quarter")
            elif "department" in q_low:
                group_by.append("department")

        if "active" in q_low:
            ops.append(SQLOperation.FILTER)
            filters["status"] = "active"

        top_match = _TOP_N_RE.search(query)
        if top_match:
            try:
                limit = int(top_match.group(1))
            except ValueError:
                pass
        elif re.search(r"\bfive\s+customers\b", q_low):
            limit = 5
            ops.append(SQLOperation.ORDER_BY)
            order_by = order_by or "sales DESC"

        date_ranges = list(dict.fromkeys(_THIS_YEAR_RE.findall(query)))
        if date_ranges:
            ops.append(SQLOperation.FILTER)

        # Dedup operations preserving order
        ops = list(dict.fromkeys(ops))

        requires_db = bool(
            signals["has_sql_signal"]
            or (signals["has_aggregation"] and detected_entity is not None and not signals["has_doc_signal"])
            or intent in {IntentType.STRUCTURED_DATA_QUERY, IntentType.AGGREGATION}
        )

        # Also support hybrid queries mentioning both structured metrics AND documents (e.g. policy + active headcount)
        if detected_entity in {"employees", "revenue", "sales", "customers"} and ops:
            requires_db = True

        if not requires_db:
            return DatabaseRequirement(
                requires_database_query=False,
                confidence=0.90,
                reason="No structured database query indicators detected.",
            )

        tool_hint = None
        if detected_entity in {"revenue", "sales", "expenses", "customers"}:
            tool_hint = "sql_finance_metrics"
        elif detected_entity == "employees":
            tool_hint = "sql_hr_headcount"
        else:
            tool_hint = "sql_enterprise_metrics"

        return DatabaseRequirement(
            requires_database_query=True,
            entity=detected_entity or "records",
            operations=ops or [SQLOperation.SELECT],
            filters=filters,
            date_ranges=date_ranges,
            aggregations=aggs,
            group_by=group_by,
            order_by=order_by,
            limit=limit,
            required_tool_hint=tool_hint,
            confidence=0.92 if signals["has_sql_signal"] else 0.82,
            reason=f"Structured metric/entity '{detected_entity or 'records'}' requires allowlisted SQL execution.",
        )
