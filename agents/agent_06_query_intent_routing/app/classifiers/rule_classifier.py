"""Deterministic rule-based pattern matching and extensible domain registry."""
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from agents.agent_06_query_intent_routing.app.config.settings import (
    DEFAULT_DOMAIN_TAXONOMY,
    settings,
)

GREETING_PATTERNS = [
    re.compile(r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|greetings|hola|namaste)[!.\s]*$", re.IGNORECASE),
    re.compile(r"^\s*(hi|hello|hey)\s+(there|assistant|bot|ai|team)[!.\s]*$", re.IGNORECASE),
]

THANK_YOU_PATTERNS = [
    re.compile(r"^\s*(thanks|thank\s+you|thx|much\s+appreciated|ty|great,?\s+thanks?)[!.\s]*$", re.IGNORECASE),
]

GOODBYE_PATTERNS = [
    re.compile(r"^\s*(bye|goodbye|see\s+you|talk\s+later|have\s+a\s+good\s+day|exit|quit)[!.\s]*$", re.IGNORECASE),
]

CHITCHAT_PATTERNS = [
    re.compile(r"^\s*(how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do|ok|okay|cool|got\s+it|nice)[!?\.\s]*$", re.IGNORECASE),
]

FOLLOW_UP_PATTERNS = [
    re.compile(r"^\s*(what|how)\s+about\b", re.IGNORECASE),
    re.compile(r"\b(explain\s+(?:it|that|this)(?:\s+further)?|simplify\s+that|in\s+simple\s+words|elaborate(?:\s+on\s+(?:it|that|this))?|tell\s+me\s+more|more\s+details)\b", re.IGNORECASE),
    re.compile(r"\b(compare\s+(?:it|that|this)\s+with|and\s+(?:for|what\s+about)\s+(?:last\s+year|20\d{2}|that|it))\b", re.IGNORECASE),
    re.compile(r"^\s*(and|also|why|can\s+you\s+clarify|expand\s+on\s+(?:that|this))\b", re.IGNORECASE),
]

COMPARISON_RE = re.compile(
    r"\b(compare|comparison|difference|differences|versus|vs\.?|changes?\s+between|contrast|changed\s+from)\b",
    re.IGNORECASE,
)
SUMMARIZATION_RE = re.compile(
    r"\b(summarize|summary|overview|tl;?dr|brief\s+summary|key\s+takeaways|high-level\s+summary)\b",
    re.IGNORECASE,
)
REPORT_GEN_RE = re.compile(
    r"\b(generate\s+(?:a\s+)?report|create\s+(?:a\s+)?report|executive\s+report|export\s+(?:a\s+)?report|draft\s+(?:a\s+)?report)\b",
    re.IGNORECASE,
)
AGGREGATION_RE = re.compile(
    r"\b(how\s+many|count\s+of|total\s+number|sum\s+of|average|avg|minimum|min|maximum|max|top\s+\d+|highest|lowest|group\s+by|monthly\s+revenue)\b",
    re.IGNORECASE,
)
SQL_METRIC_RE = re.compile(
    r"\b(currently\s+active|employees?\s+(?:are|with|by)|monthly\s+revenue|quarterly\s+revenue|highest\s+sales|customers?\s+with|active\s+headcount|total\s+sales|revenue\s+for\s+this\s+year|average\s+deal|top\s+\d+\s+customers?)\b",
    re.IGNORECASE,
)
ACTION_API_RE = re.compile(
    r"\b(create\s+(?:a\s+)?(?:support\s+|it\s+)?ticket|open\s+(?:a\s+)?(?:support\s+|it\s+)?ticket|send\s+(?:an?\s+)?email|trigger\s+(?:a\s+)?webhook|submit\s+(?:a\s+)?request|approve|schedule\s+meeting|call\s+(?:the\s+)?api|fetch\s+live)\b",
    re.IGNORECASE,
)
DOC_KEYWORDS_RE = re.compile(
    r"\b(policy|policies|handbook|guideline|guidelines|sop|contract|agreement|document|documents|pdf|report|clause|"
    r"leave|pto|vacation|sick|holidays?|entitlement|maternity|paternity|bereavement|probation|notice\s+period|"
    r"overtime|reimbursement|allowance|weeks?|days\s+per\s+year|security\s+policy|compliance|onboarding|"
    r"retention|recruitment|benefits|nda|manual|"
    r"skills?|technolog(?:y|ies)|tech(?:nical|inal)?\s*stack|projects?|features?|architecture|applications?|"
    r"platforms?|achievements?|certifications?|internships?|backend|frontend|frameworks?|libraries|tools?|modules?|components?|systems?|"
    r"located|location|address|headquarter(?:s|ed)?|hq|campus|branch|office|city|state|country|"
    r"university|college|school|institute|institution|academy|education|bachelors?|masters?|degree|cgpa|gpa|percentage|"
    r"matriculation|intermediate|studied|graduated|graduation|company|organization|employer|role|designation|experience|resume|cv|profile)\b",
    re.IGNORECASE,
)
TENANT_POSSESSIVE_RE = re.compile(
    r"\b(our|my\s+company|company's|internal|employee|hr|finance|compliance|organization)\b",
    re.IGNORECASE,
)
YEAR_OR_VERSION_RE = re.compile(r"\b(20\d{2}|v\d+(?:\.\d+)?|version\s+\d+|q[1-4]\s*20\d{2}|last\s+year|this\s+year)\b", re.IGNORECASE)
MULTI_DOC_RE = re.compile(
    r"\b(all\s+documents|across\s+(?:different\s+)?departments?|multiple\s+(?:documents|policies|files)|both\s+policies|compare\s+.*\s+and\s+.*\s+(?:policies|documents|reports))\b",
    re.IGNORECASE,
)


def load_domain_taxonomy() -> Dict[str, Dict[str, Any]]:
    """Loads extensible domain & subdomain definitions from config/env JSON override."""
    taxonomy: Dict[str, Dict[str, Any]] = {
        k: {
            "subdomains": list(v.get("subdomains", [])),
            "keywords": list(v.get("keywords", [])),
        }
        for k, v in DEFAULT_DOMAIN_TAXONOMY.items()
    }
    if settings.DOMAIN_REGISTRY_PATH:
        p = Path(settings.DOMAIN_REGISTRY_PATH)
        if p.exists():
            try:
                custom = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(custom, dict):
                    for dom, spec in custom.items():
                        if isinstance(spec, dict):
                            taxonomy[dom.upper()] = {
                                "subdomains": list(spec.get("subdomains", [])),
                                "keywords": list(spec.get("keywords", [])),
                            }
            except Exception:
                pass
    return taxonomy


class RuleClassifier:
    """Deterministic linguistic feature extractor for query classification."""

    @staticmethod
    def match_conversational(query: str) -> Optional[str]:
        q = query.strip()
        for pat in GREETING_PATTERNS:
            if pat.match(q):
                return "GREETING"
        for pat in THANK_YOU_PATTERNS:
            if pat.match(q):
                return "THANK_YOU"
        for pat in GOODBYE_PATTERNS:
            if pat.match(q):
                return "GOODBYE"
        for pat in CHITCHAT_PATTERNS:
            if pat.match(q):
                return "CHITCHAT"
        return None

    @staticmethod
    def is_follow_up_phrase(query: str) -> bool:
        return any(p.search(query) for p in FOLLOW_UP_PATTERNS)

    @staticmethod
    def extract_signals(query: str) -> Dict[str, Any]:
        conv_cat = RuleClassifier.match_conversational(query)
        years = YEAR_OR_VERSION_RE.findall(query)
        has_comp = bool(COMPARISON_RE.search(query))
        has_sum = bool(SUMMARIZATION_RE.search(query))
        has_rep = bool(REPORT_GEN_RE.search(query))
        has_agg = bool(AGGREGATION_RE.search(query))
        has_sql = bool(SQL_METRIC_RE.search(query))
        has_api = bool(ACTION_API_RE.search(query))
        has_doc = bool(DOC_KEYWORDS_RE.search(query))
        has_tenant = bool(TENANT_POSSESSIVE_RE.search(query))
        has_multi_doc = bool(MULTI_DOC_RE.search(query)) or len({y.lower() for y in years}) >= 2
        is_followup = RuleClassifier.is_follow_up_phrase(query)

        return {
            "conversational_category": conv_cat,
            "is_follow_up_phrase": is_followup,
            "has_comparison": has_comp,
            "has_summarization": has_sum,
            "has_report_gen": has_rep,
            "has_aggregation": has_agg,
            "has_sql_signal": has_sql,
            "has_api_signal": has_api,
            "has_doc_signal": has_doc,
            "has_tenant_possessive": has_tenant,
            "has_multi_doc_signal": has_multi_doc,
            "years_or_versions": list(dict.fromkeys(years)),
        }
