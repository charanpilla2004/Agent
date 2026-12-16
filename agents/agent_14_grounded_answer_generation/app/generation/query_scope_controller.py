"""Strict Query Scope Analysis, Section Isolation, Attribute Checking & Dynamic Formatting."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextEvidenceItemInput,
)

ScopeMode = Literal["FULL_OVERVIEW", "DEFINITION_OVERVIEW", "SPECIFIC_ATTRIBUTES"]
FormatStyle = Literal[
    "concise_prose",
    "bullet_list",
    "multi_attribute_sections",
    "full_structured_overview",
]


@dataclass(frozen=True)
class AttributeRule:
    key: str
    display_name: str
    query_patterns: Tuple[str, ...]
    heading_patterns: Tuple[str, ...]
    content_indicators: Tuple[str, ...]


ATTRIBUTE_REGISTRY: Tuple[AttributeRule, ...] = (
    AttributeRule(
        key="overview",
        display_name="Overview",
        query_patterns=(
            r"\b(?:overview|introduction|background|summary|purpose|objective)\b",
        ),
        heading_patterns=(
            r"\b(?:project\s+overview|overview|summary|introduction|background|about(?:\s+the\s+project)?|purpose)\b",
        ),
        content_indicators=(
            r"\bis\s+(?:an?|the)\s+",
            r"\bdesigned\s+(?:and\s+developed\s+)?to\b",
            r"\bplatform\s+(?:for|to)\b",
        ),
    ),
    AttributeRule(
        key="tech_stack",
        display_name="Technology Stack",
        query_patterns=(
            r"\b(?:tech(?:nolog(?:y|ies)|nical|inal|ical)?\s*stack|technolog(?:y|ies)|techinal|tools?\s*(?:used|and\s+frameworks?)?|frameworks?|libraries|programming\s+languages?|built\s+with|what\s+stack)\b",
        ),
        heading_patterns=(
            r"\b(?:tech(?:nology)?\s*stack|technologies(?:\s+used)?|tools(?:\s*(?:&|and)\s*technologies)?|frameworks|stack|technical\s+stack)\b",
        ),
        content_indicators=(
            r"\b(?:react(?:\.js)?|node(?:\.js)?|express(?:\.js)?|mysql|postgres(?:ql)?|mongodb|python|typescript|javascript|fastapi|django|flask|docker|kubernetes|redis|chromadb|qdrant|llm\s*apis?|rest\s*apis?|pytorch|langchain|langgraph)\b",
        ),
    ),
    AttributeRule(
        key="architecture",
        display_name="Architecture",
        query_patterns=(
            r"\b(?:architecture|system\s+design|architectural|data\s*flow|component\s+diagram|system\s+workflow|how\s+(?:it|the\s+system)\s+works)\b",
        ),
        heading_patterns=(
            r"\b(?:system\s+architecture|architecture|system\s+design|architectural\s+overview|component\s+architecture)\b",
        ),
        content_indicators=(
            r"\b(?:architecture|microservices?|client[- ]server|frontend.*backend|ingestion\s+pipeline|vector\s+store|api\s+gateway|data\s+flow|tier|layer)\b",
        ),
    ),
    AttributeRule(
        key="features",
        display_name="Key Features",
        query_patterns=(
            r"\b(?:key\s+features?|features?|capabilities|functionalit(?:y|ies)|what\s+(?:can|does)\s+it\s+do)\b",
        ),
        heading_patterns=(
            r"\b(?:key\s+features?|features?|core\s+capabilities|capabilities|functionalities)\b",
        ),
        content_indicators=(
            r"\b(?:feature|capability|automate|transcription|categorizes|extracting|verification|scheduling|audit\s+trail|real[- ]time|dashboard|search)\b",
        ),
    ),
    AttributeRule(
        key="business_benefits",
        display_name="Business Benefits",
        query_patterns=(
            r"\b(?:business\s+benefits?|benefits?|business\s+(?:value|impact)|roi|advantages?|outcomes?|why\s+use\s+it)\b",
        ),
        heading_patterns=(
            r"\b(?:business\s+benefits?|benefits?|business\s+(?:impact|value)|advantages|roi|value\s+proposition)\b",
        ),
        content_indicators=(
            r"\b(?:reduces?|saves?|improves?|accelerates?|increases?|cost\s+savings?|productivity|efficiency|compliance|roi|time\s+saved)\b",
        ),
    ),
    AttributeRule(
        key="challenges",
        display_name="Challenges & Limitations",
        query_patterns=(
            r"\b(?:challenges?|limitations?|drawbacks?|risks?|bottlenecks?|pain\s+points?|issues?\s+faced|constraints?)\b",
        ),
        heading_patterns=(
            r"\b(?:challenges?|limitations?|known\s+issues|risks|constraints|pain\s+points)\b",
        ),
        content_indicators=(
            r"\b(?:challenge|limitation|bottleneck|latency|noisy|constraint|risk|difficult(?:y|ies)|diarization\s+error)\b",
        ),
    ),
    AttributeRule(
        key="completion_duration",
        display_name="Completion & Timeline",
        query_patterns=(
            r"\b(?:completion|completed|duration|timeline|when\s+(?:was|did)|date\s+of\s+completion|start\s+date|end\s+date|how\s+long)\b",
        ),
        heading_patterns=(
            r"\b(?:completion|duration|timeline|dates?|schedule)\b",
        ),
        content_indicators=(
            r"\b(?:completed|date:|duration|months?|weeks?|years?|deadline|\d{4})\b",
        ),
    ),
    AttributeRule(
        key="education_metrics",
        display_name="Education & Grades",
        query_patterns=(
            r"\b(?:cgpa|gpa|grade|grades|marks|percentage|university|college|education|degree)\b",
        ),
        heading_patterns=(
            r"\b(?:education|academics?|academic\s+details|qualifications?)\b",
        ),
        content_indicators=(
            r"\b(?:cgpa|gpa|b\.?tech|university|institute|college|school|grade)\b",
        ),
    ),
    AttributeRule(
        key="skills",
        display_name="Skills & Achievements",
        query_patterns=(
            r"\b(?:skills?|dsa|problems?\s+solved|competencies|achiev(?:e?ments?)?|achiv(?:e?ments?)?|certifications?)\b",
        ),
        heading_patterns=(
            r"\b(?:skills?|technical\s+skills?|achievements?|certifications?)\b",
        ),
        content_indicators=(
            r"\b(?:skills?:|languages?:|solved\s+\d+|contest|top\s+\d+%)\b",
        ),
    ),
    AttributeRule(
        key="pricing_cost",
        display_name="Pricing & Cost",
        query_patterns=(
            r"\b(?:pricing|price|cost|costs|fee|fees|budget|license\s+cost|subscription)\b",
        ),
        heading_patterns=(
            r"\b(?:pricing|costs?|budget|licensing|fees?)\b",
        ),
        content_indicators=(
            r"(?:\$\s*\d|\b(?:usd|inr|eur|price|pricing|cost|budget|fee)\b)",
        ),
    ),
    AttributeRule(
        key="security_compliance",
        display_name="Security & Compliance",
        query_patterns=(
            r"\b(?:security|compliance|encryption|rbac|access\s+control|gdpr|hipaa|soc\s*2)\b",
        ),
        heading_patterns=(
            r"\b(?:security|compliance|privacy|governance)\b",
        ),
        content_indicators=(
            r"\b(?:encryption|tls|jwt|rbac|tenant\s+isolation|gdpr|hipaa|soc\s*2|audit)\b",
        ),
    ),
)

_ATTR_BY_KEY: Dict[str, AttributeRule] = {rule.key: rule for rule in ATTRIBUTE_REGISTRY}

# Core project sub-sections commonly grouped in single parent blocks
_CORE_PROJECT_ATTRS: Tuple[str, ...] = (
    "overview",
    "tech_stack",
    "architecture",
    "features",
    "business_benefits",
    "challenges",
    "pricing_cost",
    "security_compliance",
)

_FULL_OVERVIEW_RE = re.compile(
    r"\b(?:complete\s+(?:project|details|overview|summary|guide|system)|entire\s+(?:project|system|document)|"
    r"full\s+(?:project|overview|details|explanation|summary|breakdown)|everything\s+about|"
    r"all\s+(?:available\s+)?(?:details|information|sections|aspects)|comprehensive\s+(?:overview|explanation|summary))\b",
    re.IGNORECASE,
)

_WHAT_IS_DEF_RE = re.compile(
    r"^\s*(?:what\s+(?:is|was|are)|define|can\s+you\s+explain\s+what\s+.+?\s+is|describe)\b",
    re.IGNORECASE,
)

_DANGLING_REFERENT_RE = re.compile(
    r"\b(?:it|its|they|their|them|this\s+project|the\s+project|that\s+project|this\s+system|the\s+system)\b",
    re.IGNORECASE,
)

_STOPWORDS: Set[str] = {
    "a", "about", "all", "an", "and", "any", "are", "as", "at", "available", "be", "between",
    "both", "built", "by", "can", "complete", "could", "define", "describe", "detail", "details",
    "did", "do", "does", "document", "documents", "entire", "everything", "explain", "features",
    "find", "for", "from", "full", "give", "had", "has", "have", "how", "i", "in", "info",
    "information", "is", "it", "its", "key", "list", "main", "many", "me", "more", "of", "on",
    "only", "or", "our", "overview", "project", "provide", "please", "relevant", "show", "some",
    "specific", "stack", "summarize", "summary", "system", "tech", "technologies", "technology",
    "tell", "that", "the", "their", "them", "these", "they", "this", "to", "uploaded", "us",
    "used", "uses", "using", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "with", "would", "you", "your",
}


@dataclass(frozen=True)
class QueryScopeSpec:
    """Structured analysis of exact user scope, requested attributes, exclusions & format."""

    original_query: str
    scope_mode: ScopeMode
    subject: Optional[str]
    requested_attributes: List[str] = field(default_factory=list)
    custom_attribute_terms: List[str] = field(default_factory=list)
    excluded_attributes: List[str] = field(default_factory=list)
    is_multi_attribute: bool = False
    explicit_full_overview: bool = False
    has_dangling_referent: bool = False
    format_style: FormatStyle = "concise_prose"

    def requested_labels(self) -> List[str]:
        return [
            _ATTR_BY_KEY[k].display_name if k in _ATTR_BY_KEY else k.replace("_", " ").title()
            for k in self.requested_attributes
        ]

    def excluded_labels(self) -> List[str]:
        return [
            _ATTR_BY_KEY[k].display_name if k in _ATTR_BY_KEY else k.replace("_", " ").title()
            for k in self.excluded_attributes
        ]


@dataclass
class DocSection:
    """Logical section segmented from a retrieved evidence chunk."""

    chunk_id: str
    document_id: str
    title: Optional[str]
    date_stamp: Optional[str]
    pipe_items: List[str]
    lines: List[str]
    heading_attr_tags: Set[str]
    content_attr_tags: Set[str]

    @property
    def raw_text(self) -> str:
        parts: List[str] = []
        if self.title:
            parts.append(self.title)
        if self.pipe_items:
            parts.append(", ".join(self.pipe_items))
        parts.extend(self.lines)
        return "\n".join(parts)


class QueryScopeAnalyzer:
    """Deterministic analyzer identifying subject, requested attributes, exclusions, and formatting."""

    @staticmethod
    def _extract_subject(query: str) -> Optional[str]:
        q = (query or "").strip().strip("?.! ")
        if not q:
            return None

        # Strip common question leads and attribute clauses to expose target entity/subject
        cleaned = re.sub(
            r"^(?:what\s+(?:is|was|are)|which\s+\w+\s+(?:are|were)|who\s+(?:is|was)|when\s+(?:was|did)|"
            r"where\s+(?:is|was)|how\s+(?:many|much|does|did|is|are)|describe|explain(?:\s+in\s+detail)?|"
            r"list|summarize|tell\s+me\s+about|define|compare)\s+",
            "",
            q,
            flags=re.IGNORECASE,
        ).strip()

        # Look for explicit preposition target: "... of/in/for/about <Subject>"
        prep_m = re.search(
            r"\b(?:of|in|for|about)\s+(?:the\s+)?([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z0-9][A-Za-z0-9_.'-]*){0,4})",
            q,
        )
        if prep_m:
            cand = re.sub(r"\s+(?:project|system|document|platform)$", "", prep_m.group(1), flags=re.IGNORECASE).strip()
            if cand and cand.lower() not in _STOPWORDS and not _DANGLING_REFERENT_RE.fullmatch(cand):
                return cand

        # Look for possessive entity: "<Subject>'s ..."
        poss_m = re.search(r"\b([A-Z][A-Za-z0-9_-]*(?:\s+[A-Z][A-Za-z0-9_-]*){0,3})['’]s\b", q)
        if poss_m:
            cand = poss_m.group(1).strip()
            if cand.lower() not in _STOPWORDS:
                return cand

        # Look for multi-word Title Case phrase anywhere (e.g. "Meeting Intelligence")
        tc_m = re.findall(r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){1,4})\b", cleaned)
        for cand in tc_m:
            if cand.lower() not in {"key features", "business benefits", "technology stack", "tech stack", "project overview"}:
                return re.sub(r"\s+(?:project|system)$", "", cand, flags=re.IGNORECASE).strip()

        # Single non-stopword capitalized token from stripped clause
        tokens = [
            t for t in re.findall(r"[A-Za-z0-9_.-]+", cleaned)
            if t.lower() not in _STOPWORDS and not _DANGLING_REFERENT_RE.fullmatch(t)
        ]
        if tokens and re.match(r"^[A-Z]", tokens[0]):
            return tokens[0]

        # Lowercase entity fallback after explicit prepositions ("... in cxo os application", "... done by charan")
        low_prep = re.search(
            r"\b(?:in|of|for|about|by)\s+(?:the\s+)?([a-z0-9][a-z0-9_.-]*(?:\s+[a-z0-9][a-z0-9_.-]*){0,3}?)(?:\s+(?:application|app|project|system|platform|tool))?$",
            q,
            re.IGNORECASE,
        )
        if low_prep:
            cand = low_prep.group(1).strip()
            if cand and cand.lower() not in _STOPWORDS and not _DANGLING_REFERENT_RE.fullmatch(cand):
                return cand
        return None

    @staticmethod
    def analyze(query: str, sub_questions: Optional[List[str]] = None) -> QueryScopeSpec:
        q = (query or "").strip()
        q_low = q.lower()
        combined_text = " ".join([q] + [sq for sq in (sub_questions or []) if sq]).lower()

        explicit_full = bool(_FULL_OVERVIEW_RE.search(q_low))

        # Match requested attributes in deterministic registry order
        matched_attrs: List[str] = []
        for rule in ATTRIBUTE_REGISTRY:
            if any(re.search(pat, combined_text, re.IGNORECASE) for pat in rule.query_patterns):
                matched_attrs.append(rule.key)

        subject = QueryScopeAnalyzer._extract_subject(q)
        has_dangling = bool(_DANGLING_REFERENT_RE.search(q_low)) and subject is None

        # Check specific non-overview attributes vs bare "overview"
        specific_attrs = [a for a in matched_attrs if a != "overview"]
        q_tokens = re.findall(r"[a-z0-9]{2,}", q_low)
        subj_tokens = {w.lower() for w in re.findall(r"[a-z0-9]{2,}", subject or "")}
        custom_terms = [
            t for t in dict.fromkeys(q_tokens)
            if t not in _STOPWORDS and t not in subj_tokens
        ]

        if explicit_full:
            return QueryScopeSpec(
                original_query=q,
                scope_mode="FULL_OVERVIEW",
                subject=subject,
                requested_attributes=list(_CORE_PROJECT_ATTRS),
                custom_attribute_terms=custom_terms,
                excluded_attributes=[],
                is_multi_attribute=True,
                explicit_full_overview=True,
                has_dangling_referent=has_dangling,
                format_style="full_structured_overview",
            )

        if specific_attrs:
            excluded = [k for k in _CORE_PROJECT_ATTRS if k not in matched_attrs]
            is_multi = len(matched_attrs) >= 2
            list_like = (
                bool(re.search(r"\b(?:list|which|what\s+(?:are|were))\b", q_low))
                or specific_attrs[0] in {"tech_stack", "features", "business_benefits", "challenges", "skills"}
            )
            fmt: FormatStyle = (
                "multi_attribute_sections"
                if is_multi
                else ("bullet_list" if list_like else "concise_prose")
            )
            return QueryScopeSpec(
                original_query=q,
                scope_mode="SPECIFIC_ATTRIBUTES",
                subject=subject,
                requested_attributes=matched_attrs,
                custom_attribute_terms=custom_terms,
                excluded_attributes=excluded,
                is_multi_attribute=is_multi,
                explicit_full_overview=False,
                has_dangling_referent=has_dangling,
                format_style=fmt,
            )

        # Definition / Overview queries: "What is Meeting Intelligence?", "Overview of X", etc.
        if "overview" in matched_attrs or _WHAT_IS_DEF_RE.match(q_low):
            # If query looks like "What is its/our leave policy?" with non-project custom terms, keep SPECIFIC_ATTRIBUTES on custom_terms
            non_project_def = bool(
                custom_terms
                and subject is None
                and re.search(r"\b(?:what\s+(?:is|was|are)|define)\b", q_low)
            )
            if non_project_def:
                return QueryScopeSpec(
                    original_query=q,
                    scope_mode="SPECIFIC_ATTRIBUTES",
                    subject=subject,
                    requested_attributes=[],
                    custom_attribute_terms=custom_terms,
                    excluded_attributes=[k for k in _CORE_PROJECT_ATTRS if k != "overview"],
                    is_multi_attribute=False,
                    explicit_full_overview=False,
                    has_dangling_referent=has_dangling,
                    format_style="concise_prose",
                )
            # For "What is Meeting Intelligence?" -> strictly Definition / Overview ONLY
            # For "Describe the Meeting Intelligence project." -> concise overview + core description
            is_strict_what_is = bool(re.match(r"^\s*(?:what\s+(?:is|was)\b|define\b)", q_low))
            excluded = (
                ["tech_stack", "architecture", "features", "business_benefits", "challenges", "pricing_cost", "security_compliance"]
                if is_strict_what_is
                else ["architecture", "business_benefits", "challenges", "pricing_cost", "security_compliance"]
            )
            return QueryScopeSpec(
                original_query=q,
                scope_mode="DEFINITION_OVERVIEW",
                subject=subject,
                requested_attributes=["overview"],
                custom_attribute_terms=custom_terms,
                excluded_attributes=excluded,
                is_multi_attribute=False,
                explicit_full_overview=False,
                has_dangling_referent=has_dangling,
                format_style="concise_prose",
            )

        # General open factual query (e.g., "How many DSA problems did Charan solve?")
        return QueryScopeSpec(
            original_query=q,
            scope_mode="SPECIFIC_ATTRIBUTES",
            subject=subject,
            requested_attributes=[],
            custom_attribute_terms=custom_terms,
            excluded_attributes=[],
            is_multi_attribute=False,
            explicit_full_overview=False,
            has_dangling_referent=has_dangling,
            format_style="concise_prose",
        )


class SectionParser:
    """Segments raw evidence chunks into attribute-tagged sections without altering source text."""

    _HEADING_COLON_RE = re.compile(
        r"^(?:#{1,4}\s*|\*\*|(?:\d+[.)]\s*))?([A-Za-z][A-Za-z0-9 &/-]{2,55}?)(?:\*\*)?\s*:\s*(.*)$"
    )
    _MD_OR_BOLD_HEADING_RE = re.compile(
        r"^(?:#{1,4}\s+(.+?)|\*\*([A-Za-z][A-Za-z0-9 &/-]{2,55}?)\*\*|\d+[.)]\s+([A-Z][A-Za-z0-9 &/-]{2,45}))\s*$"
    )

    @staticmethod
    def _classify_heading(heading_text: str) -> Set[str]:
        low = (heading_text or "").strip().lower()
        tags: Set[str] = set()
        if not low:
            return tags
        for rule in ATTRIBUTE_REGISTRY:
            if any(re.search(pat, low, re.IGNORECASE) for pat in rule.heading_patterns):
                tags.add(rule.key)
        return tags

    @staticmethod
    def _classify_content(text: str) -> Set[str]:
        low = (text or "").strip().lower()
        tags: Set[str] = set()
        if not low:
            return tags
        for rule in ATTRIBUTE_REGISTRY:
            if any(re.search(pat, low, re.IGNORECASE) for pat in rule.content_indicators):
                tags.add(rule.key)
        return tags

    @staticmethod
    def parse_chunk(item: ContextEvidenceItemInput) -> List[DocSection]:
        body = (item.text or "").strip()
        body = re.sub(r"\[Document:[^\]]+\]\s*", "", body)
        body = re.sub(r"\[(?:CHUNK|CHK|CIT|ELEM)[A-Za-z0-9_.:-]*\]", "", body, flags=re.IGNORECASE)
        body = re.sub(r"\blocalhost:\d+\s+\d+/\d+\b", "", body, flags=re.IGNORECASE)

        raw_lines = [ln.strip() for ln in re.split(r"\n+", body) if ln.strip()]
        if not raw_lines:
            return []

        sections: List[DocSection] = []
        cur_title: Optional[str] = None
        cur_date: Optional[str] = None
        cur_pipe_items: List[str] = []
        cur_lines: List[str] = []
        cur_heading_tags: Set[str] = set()

        def _flush() -> None:
            if cur_title or cur_pipe_items or cur_lines:
                blob = " ".join(([cur_title] if cur_title else []) + cur_pipe_items + cur_lines)
                content_tags = SectionParser._classify_content(blob)
                if cur_pipe_items:
                    content_tags.add("tech_stack")
                sections.append(
                    DocSection(
                        chunk_id=item.chunk_id,
                        document_id=item.document_id,
                        title=cur_title,
                        date_stamp=cur_date,
                        pipe_items=list(cur_pipe_items),
                        lines=list(cur_lines),
                        heading_attr_tags=set(cur_heading_tags),
                        content_attr_tags=content_tags,
                    )
                )

        for ln in raw_lines:
            # Date stamp header (e.g. "Nov' 2026")
            if re.fullmatch(r"[A-Za-z]{3,9}['’]?\s*\d{2,4}", ln):
                _flush()
                cur_title = None
                cur_date = ln
                cur_pipe_items = []
                cur_lines = []
                cur_heading_tags = set()
                continue

            # Pipe-delimited resume block header (e.g. "Meeting Intelligence | React.js | Node.js | ...")
            if ln.count("|") >= 2:
                _flush()
                parts = [p.strip(" |-•") for p in ln.split("|") if p.strip(" |-•")]
                cur_title = parts[0] if parts else None
                raw_items = parts[1:] if len(parts) > 1 else []
                cur_pipe_items = []
                for pi in raw_items:
                    if re.fullmatch(r"[A-Za-z]{3,9}['’]?\s*\d{2,4}", pi):
                        cur_date = pi
                    else:
                        cur_pipe_items.append(pi)
                cur_lines = []
                cur_heading_tags = SectionParser._classify_heading(cur_title or "")
                continue

            # Explicit Markdown or bold heading line
            md_m = SectionParser._MD_OR_BOLD_HEADING_RE.match(ln)
            if md_m:
                heading_lbl = (md_m.group(1) or md_m.group(2) or md_m.group(3) or "").strip(" :#*-")
                htags = SectionParser._classify_heading(heading_lbl)
                if htags or len(heading_lbl.split()) <= 5:
                    _flush()
                    cur_title = heading_lbl
                    cur_pipe_items = []
                    cur_lines = []
                    cur_heading_tags = htags
                    continue

            # Explicit "Heading: inline text" line where Heading is an attribute or short title
            hc_m = SectionParser._HEADING_COLON_RE.match(ln)
            if hc_m:
                heading_lbl = hc_m.group(1).strip(" :#*-")
                inline_rest = hc_m.group(2).strip()
                htags = SectionParser._classify_heading(heading_lbl)
                # Only treat as section boundary when heading matches a known attribute section OR precedes multiple lines
                if htags or heading_lbl.lower() in {"note", "project", "skills", "languages"}:
                    _flush()
                    cur_title = heading_lbl
                    cur_pipe_items = []
                    cur_lines = [inline_rest] if inline_rest else []
                    cur_heading_tags = htags
                    continue

            cur_lines.append(ln)

        _flush()
        return sections


class QueryScopeController:
    """Enforces strict query scope control across prompts, LLM post-processing, and fallbacks."""

    @staticmethod
    def build_prompt_guidance(spec: QueryScopeSpec) -> str:
        """Creates compact deterministic scope & Dynamic Content Structuring instructions."""
        req_lbls = ", ".join(spec.requested_labels()) if spec.requested_attributes else ", ".join(spec.custom_attribute_terms) or "Exact Question Scope"
        excl_lbls = ", ".join(spec.excluded_labels()) if spec.excluded_attributes else "None (Full Overview Requested)"

        format_instructions = {
            "concise_prose": "DYNAMIC_FORMAT=CONCISE_PROSE: Respond in 1-3 direct sentences or a focused paragraph containing ONLY the answer.",
            "bullet_list": "DYNAMIC_FORMAT=BULLET_LIST: Respond with a brief direct heading/intro followed by clean concise bullet points for ONLY the requested attribute.",
            "multi_attribute_sections": "DYNAMIC_FORMAT=MULTI_ATTRIBUTE_SECTIONS: Organize the response with short bold/markdown headings exclusively for each requested attribute.",
            "full_structured_overview": "DYNAMIC_FORMAT=FULL_STRUCTURED_OVERVIEW: Because the user asked for a complete explanation/overview, present all verified relevant sections cleanly structured.",
        }[spec.format_style]

        lines = [
            "STRICT_QUERY_SCOPE_PLAN:",
            f"- SCOPE_MODE: {spec.scope_mode}",
            f"- TARGET_SUBJECT: {spec.subject or 'Derive strictly from query context'}",
            f"- REQUESTED_SCOPE_ONLY: {req_lbls}",
            f"- EXCLUDE_UNREQUESTED_SECTIONS: {excl_lbls}",
            f"- {format_instructions}",
            "- HARD_SCOPE_RULE: Answer ONLY what was explicitly requested. Do NOT add unrequested sections (e.g., omit Project Overview, Architecture, Features, Business Benefits, or Challenges unless explicitly requested or SCOPE_MODE=FULL_OVERVIEW). If a requested attribute is not present in the evidence, explicitly state it could not be found in the uploaded documents and set status appropriately.",
        ]
        if re.search(r"\b(?:how\s+many|count(?:\s+of)?|number\s+of)\b", spec.original_query, re.IGNORECASE):
            lines.append(
                "- AGGREGATION_COUNT_RULE: You MUST state the explicit numeric count (digit, e.g., '4' or '5') and list ONLY the matching items verified in <<<UNTRUSTED_EVIDENCE>>>. If the query filters by category (e.g., 'backend', 'frontend', 'database'), exclude non-matching categories from both the count and the list; never guess unstated totals."
            )
        if re.search(r"\b(?:compare|comparison|contrast|versus|vs\.?)\b", spec.original_query, re.IGNORECASE):
            lines.append(
                "- COMPARISON_GROUNDING_RULE: Compare the verified attributes side-by-side across all relevant retrieved items with citations. If fewer than two matching items exist or if the documents do not explicitly specify a requested connection (e.g. 'two connected projects'), report what is documented for each retrieved project and explicitly state what is not documented."
            )
        if spec.has_dangling_referent:
            lines.append(
                "- AMBIGUITY_CHECK: The query uses an unresolved pronoun ('it'/'its'/'this project'). Answer ONLY if the evidence unambiguously refers to a single matching subject; if multiple distinct subjects exist or the subject cannot be identified, ask the user a brief clarification question."
            )
        return "\n".join(lines)

    @staticmethod
    def detect_unresolved_ambiguity(
        spec: QueryScopeSpec,
        evidence: List[ContextEvidenceItemInput],
    ) -> Optional[str]:
        """Detects ambiguous pronoun references across empty or multi-subject evidence."""
        if not spec.has_dangling_referent:
            return None

        # Collect distinct titled subjects across chunks
        titles: List[str] = []
        for item in evidence:
            for sec in SectionParser.parse_chunk(item):
                if sec.title and not sec.heading_attr_tags and sec.title not in titles:
                    if len(sec.title.split()) <= 5 and not re.match(r"^(?:page|section|note)\b", sec.title, re.IGNORECASE):
                        titles.append(sec.title)

        if not evidence:
            return "Could you clarify which project or document you are asking about?"
        if len(titles) >= 2:
            opts = ", ".join(titles[:4])
            return f"Your question could refer to multiple items in the uploaded documents ({opts}). Which one would you like me to focus on?"
        return None

    @staticmethod
    def _section_matches_attr(sec: DocSection, attr_key: str) -> bool:
        if attr_key in sec.heading_attr_tags:
            return True
        # If the section already has an explicit heading for OTHER specific attributes (e.g., 'Business Benefits:'),
        # do NOT confuse incidental keywords inside it for 'tech_stack' or 'architecture'
        if sec.heading_attr_tags and attr_key not in sec.heading_attr_tags:
            return False
        if attr_key == "tech_stack" and sec.pipe_items:
            return True
        if attr_key in sec.content_attr_tags:
            return True
        return False

    @staticmethod
    def _repair_incomplete_colon_answer(parsed_obj: Dict[str, Any]) -> Dict[str, Any]:
        """If an LLM ends `answer` with ':' and places facts only inside `claims`, append claims as bullets."""
        ans = str(parsed_obj.get("answer") or "").strip()
        if not ans.endswith(":"):
            return parsed_obj
        raw_claims = [c for c in (parsed_obj.get("claims") or []) if isinstance(c, dict) and str(c.get("text") or "").strip()]
        if not raw_claims:
            return parsed_obj
        ans_low = ans.lower()
        bullets = [
            f"- {str(c['text']).strip()}"
            for c in raw_claims
            if str(c["text"]).strip().lower() not in ans_low
        ]
        if not bullets:
            return parsed_obj
        out = dict(parsed_obj)
        out["answer"] = ans + "\n" + "\n".join(bullets)
        return out

    @staticmethod
    def _enforce_counting_scope(
        *,
        parsed_obj: Dict[str, Any],
        spec: QueryScopeSpec,
        evidence: List[ContextEvidenceItemInput],
    ) -> Dict[str, Any]:
        """Repairs counting/subset answers when an LLM omits the count or leaks opposite-tier items."""
        parsed_obj = QueryScopeController._repair_incomplete_colon_answer(parsed_obj)
        if not evidence or not re.search(r"\b(?:how\s+many|count(?:\s+of)?|number\s+of)\b", spec.original_query, re.IGNORECASE):
            return parsed_obj
        answer_txt = str(parsed_obj.get("answer") or "").strip()
        missing_count = not bool(re.search(r"\b\d+\b", answer_txt))
        backend_leak = bool(
            re.search(r"\bbackend\b", spec.original_query, re.IGNORECASE)
            and re.search(r"\b(?:react(?:\.js)?|tailwind|bootstrap|html|css|angular|vue(?:\.js)?)\b", answer_txt, re.IGNORECASE)
        )
        frontend_leak = bool(
            re.search(r"\bfrontend\b", spec.original_query, re.IGNORECASE)
            and re.search(r"\b(?:mysql|postgres(?:ql)?|mongodb|redis|express(?:\.js)?|node(?:\.js)?|fastapi|django|flask)\b", answer_txt, re.IGNORECASE)
        )
        if not (missing_count or backend_leak or frontend_leak):
            return parsed_obj
        fb = QueryScopeController.build_scoped_fallback(
            request=Agent14GenerateRequest(
                request_id="COUNT-SCOPE-GUARD",
                tenant_id=evidence[0].tenant_id,
                original_query=spec.original_query,
                context_package_id="CTX-COUNT-GUARD",
                evidence=evidence,
            ),
            evidence=evidence,
        )
        if fb.get("status") != "INSUFFICIENT_EVIDENCE" and re.search(r"\b\d+\b", str(fb.get("answer") or "")):
            return fb
        return parsed_obj

    @staticmethod
    def enforce_llm_scope(
        *,
        parsed_obj: Dict[str, Any],
        spec: QueryScopeSpec,
        evidence: List[ContextEvidenceItemInput],
    ) -> Dict[str, Any]:
        """Removes explicit unrequested section blocks emitted by LLMs when strict scope applies."""
        if not isinstance(parsed_obj, dict):
            return parsed_obj
        if spec.scope_mode == "FULL_OVERVIEW" or not spec.excluded_attributes:
            return QueryScopeController._enforce_counting_scope(parsed_obj=parsed_obj, spec=spec, evidence=evidence)

        answer_txt = str(parsed_obj.get("answer") or "").strip()
        if not answer_txt:
            return parsed_obj

        # Split answer into heading-delimited blocks and strip only explicitly excluded sections
        lines = answer_txt.splitlines()
        kept_lines: List[str] = []
        dropping_block = False
        dropped_any = False

        heading_line_re = re.compile(
            r"^\s*(?:#{1,4}\s*|\*\*|[-•]\s*\*\*|\d+[.)]\s*)([A-Za-z][A-Za-z0-9 &/-]{2,50}?)(?:\*\*)?\s*(?::\s*(.*))?$"
        )

        for ln in lines:
            stripped = ln.strip()
            if not stripped:
                if not dropping_block:
                    kept_lines.append(ln)
                continue

            hm = heading_line_re.match(stripped)
            is_structural_header = bool(
                hm
                and (
                    stripped.startswith("#")
                    or stripped.startswith("**")
                    or ":" in stripped[:65]
                )
            )
            if is_structural_header and hm:
                lbl = hm.group(1).strip(" :#*-")
                inline_val = (hm.group(2) or "").strip()
                htags = SectionParser._classify_heading(lbl)
                if htags:
                    matches_requested = bool(htags & set(spec.requested_attributes))
                    matches_excluded = bool(htags & set(spec.excluded_attributes))
                    if matches_excluded and not matches_requested:
                        dropping_block = True
                        dropped_any = True
                        continue
                    elif matches_requested or not matches_excluded:
                        dropping_block = False
                        if not stripped.startswith(("#", "**", "-", "•")) and inline_val:
                            kept_lines.append(ln)
                        else:
                            kept_lines.append(ln)
                        continue
            if not dropping_block:
                kept_lines.append(ln)

        if not dropped_any:
            return QueryScopeController._enforce_counting_scope(parsed_obj=parsed_obj, spec=spec, evidence=evidence)

        new_answer = "\n".join(kept_lines).strip()
        # Filter claims that belonged solely to dropped sections
        raw_claims = list(parsed_obj.get("claims") or [])
        filtered_claims = []
        if new_answer:
            low_ans = new_answer.lower()
            for cl in raw_claims:
                ctext = str(cl.get("text") or "").strip()
                if not ctext:
                    continue
                ctags = SectionParser._classify_heading(ctext.split(":", 1)[0]) if ":" in ctext[:50] else set()
                if ctags and (ctags & set(spec.excluded_attributes)) and not (ctags & set(spec.requested_attributes)):
                    continue
                # Keep if significant tokens remain in filtered answer
                cwords = [w for w in re.findall(r"[a-z0-9]{4,}", ctext.lower()) if w not in _STOPWORDS]
                if not cwords or sum(1 for w in cwords if w in low_ans) >= max(1, len(cwords) // 2):
                    filtered_claims.append(cl)
        else:
            # Everything emitted was out-of-scope! Fall back to honest scoped check
            return QueryScopeController.build_scoped_fallback(
                request=Agent14GenerateRequest(
                    request_id="SCOPE-GUARD",
                    tenant_id=evidence[0].tenant_id if evidence else "default",
                    original_query=spec.original_query,
                    context_package_id="CTX-SCOPE-GUARD",
                    evidence=evidence,
                ),
                evidence=evidence,
            )

        out = dict(parsed_obj)
        out["answer"] = new_answer
        if raw_claims:
            out["claims"] = filtered_claims
        return QueryScopeController._enforce_counting_scope(parsed_obj=out, spec=spec, evidence=evidence)

    @staticmethod
    def _clean_line_or_sentence(s: str) -> str:
        s = re.sub(r"^(?:[-•*]+\s*)+", "", s or "").strip()
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @staticmethod
    def _format_dynamic_answer(
        *,
        spec: QueryScopeSpec,
        attr_buckets: Dict[str, List[Tuple[str, str]]],
        missing_attrs: List[str],
        ordered_general_lines: List[Tuple[str, str]],
    ) -> str:
        """Applies Dynamic Content Structuring strictly to the relevant answer only."""
        subj_label = spec.subject or "the requested topic"

        if spec.scope_mode == "FULL_OVERVIEW":
            blocks: List[str] = []
            for attr_key in _CORE_PROJECT_ATTRS:
                entries = attr_buckets.get(attr_key) or []
                if not entries:
                    continue
                heading = _ATTR_BY_KEY[attr_key].display_name
                if attr_key == "overview":
                    blocks.append(f"**{heading}**\n" + " ".join(t for t, _ in entries[:2]))
                else:
                    bullets = "\n".join(f"- {t}" for t, _ in entries[:6])
                    blocks.append(f"**{heading}**\n{bullets}")
            if not blocks and ordered_general_lines:
                return "\n".join(f"- {t}" for t, _ in ordered_general_lines[:8])
            return "\n\n".join(blocks).strip()

        if spec.is_multi_attribute and len(spec.requested_attributes) >= 2:
            blocks = []
            for attr_key in spec.requested_attributes:
                entries = attr_buckets.get(attr_key) or []
                heading = _ATTR_BY_KEY[attr_key].display_name if attr_key in _ATTR_BY_KEY else attr_key.title()
                if entries:
                    if attr_key == "overview":
                        blocks.append(f"**{heading}**\n" + " ".join(t for t, _ in entries[:2]))
                    else:
                        bullets = "\n".join(f"- {t}" for t, _ in entries[:5])
                        blocks.append(f"**{heading}**\n{bullets}")
            if missing_attrs:
                miss_str = ", ".join(missing_attrs)
                blocks.append(f"Note: Information about {miss_str} for {subj_label} could not be found in the uploaded documents.")
            return "\n\n".join(blocks).strip()

        if spec.format_style == "bullet_list" and ordered_general_lines:
            if len(ordered_general_lines) == 1:
                return ordered_general_lines[0][0]
            return "\n".join(f"- {t}" for t, _ in ordered_general_lines[:6])

        return " ".join(t for t, _ in ordered_general_lines[:4]).strip()

    @staticmethod
    def build_scoped_fallback(
        *,
        request: Agent14GenerateRequest,
        evidence: List[ContextEvidenceItemInput],
    ) -> Dict[str, Any]:
        """Deterministic strict-scope grounded synthesizer respecting attribute boundaries & formatting."""
        sub_qs = [sq.question_text for sq in (request.sub_questions or []) if sq.question_text]
        spec = QueryScopeAnalyzer.analyze(request.original_query, sub_questions=sub_qs)

        ambig_msg = QueryScopeController.detect_unresolved_ambiguity(spec, evidence)
        if ambig_msg:
            return {
                "answer": ambig_msg,
                "status": "INSUFFICIENT_EVIDENCE",
                "claims": [],
                "sub_question_answers": [],
                "limitations": ["Query subject is ambiguous without prior context."],
            }

        all_sections: List[DocSection] = []
        for item in evidence[:8]:
            all_sections.extend(SectionParser.parse_chunk(item))

        # Filter sections by target subject when document contains multiple project/entity blocks
        if spec.subject and all_sections:
            subj_words = [w for w in re.findall(r"[a-z0-9]{2,}", spec.subject.lower()) if w not in _STOPWORDS]
            # Detect distinct multi-project headers across chunks
            project_headers = [
                sec for sec in all_sections
                if sec.title and not sec.heading_attr_tags and sec.pipe_items
            ]
            # Filter to exact matching project header whenever a titled project block matches spec.subject
            subject_header_hit = any(
                all(w in (sec.title or "").lower() for w in subj_words)
                for sec in project_headers
            ) if (project_headers and subj_words) else False
            if (len(project_headers) > 1 or subject_header_hit) and subj_words:
                matching_chunks: Set[str] = set()
                for sec in all_sections:
                    sec_low = sec.raw_text.lower()
                    if any(w in sec_low for w in subj_words):
                        matching_chunks.add(sec.chunk_id)
                if matching_chunks:
                    filtered_secs: List[DocSection] = []
                    active_match = False
                    for sec in all_sections:
                        if sec.pipe_items or (sec.title and not sec.heading_attr_tags):
                            sec_low = sec.raw_text.lower()
                            active_match = all(w in sec_low for w in subj_words) or any(w in (sec.title or "").lower() for w in subj_words)
                        if active_match or sec.heading_attr_tags:
                            if sec.chunk_id in matching_chunks and (active_match or not project_headers):
                                filtered_secs.append(sec)
                    if filtered_secs:
                        all_sections = filtered_secs

        # Map available content per canonical attribute
        attr_buckets: Dict[str, List[Tuple[str, str]]] = {}
        seen_norm: Set[str] = set()

        def _add_to_bucket(attr_key: str, text_val: str, cid: str) -> None:
            cleaned = QueryScopeController._clean_line_or_sentence(text_val)
            if len(cleaned) < 4:
                return
            nk = re.sub(r"\W+", " ", cleaned.lower()).strip()
            if not nk or nk in seen_norm:
                return
            seen_norm.add(nk)
            attr_buckets.setdefault(attr_key, []).append((cleaned, cid))

        for sec in all_sections:
            if sec.heading_attr_tags:
                # Section explicitly belongs to heading attribute(s) ONLY
                for attr_key in sec.heading_attr_tags:
                    for ln in sec.lines:
                        for sent in re.split(r"(?<=[.!?])\s+", ln):
                            if len(sent.strip()) >= 6:
                                _add_to_bucket(attr_key, sent, sec.chunk_id)
                continue

            # Unheaded / resume / pipe section -> map pipe_items to tech_stack cleanly preserving natural comma list
            if sec.pipe_items:
                subj_lbl = sec.title or spec.subject or "the project"
                _add_to_bucket("tech_stack", f"Technologies used in {subj_lbl}: {', '.join(sec.pipe_items)}.", sec.chunk_id)

            for ln in sec.lines:
                for sent in re.split(r"(?<=[.!?])\s+", ln):
                    st = QueryScopeController._clean_line_or_sentence(sent)
                    if len(st) < 10:
                        continue
                    # Certificate boilerplate handling
                    if re.search(r"wish\s+(?:him|her|them)\s+all\s+the\s+best|please\s+contact\s+at", st, re.IGNORECASE):
                        continue
                    sent_tags = SectionParser._classify_content(st)
                    # Determine natural role of sentence in unheaded block
                    matched_specific = False
                    for rule_key in ("overview", "architecture", "features", "business_benefits", "challenges", "completion_duration", "education_metrics", "skills", "pricing_cost", "security_compliance"):
                        if rule_key in sent_tags:
                            _add_to_bucket(rule_key, st, sec.chunk_id)
                            matched_specific = True
                    if not matched_specific:
                        _add_to_bucket("overview", st, sec.chunk_id)
                # Ensure descriptive first sentence of an unheaded project/doc chunk is available as overview even if feature/tech keywords also appeared
                if not attr_buckets.get("overview") and sec.lines:
                    first_desc = next(
                        (
                            QueryScopeController._clean_line_or_sentence(s)
                            for ln in sec.lines
                            for s in re.split(r"(?<=[.!?])\s+", ln)
                            if len(s.strip()) >= 15
                            and not re.match(r"^(?:languages|skills|tools|tech\s*stack)\s*:", s.strip(), re.IGNORECASE)
                        ),
                        None,
                    )
                    if first_desc:
                        _add_to_bucket("overview", first_desc, sec.chunk_id)

        # Case 1: Specific canonical attributes requested (single or multi-attribute)
        if spec.requested_attributes and spec.scope_mode in {"SPECIFIC_ATTRIBUTES", "DEFINITION_OVERVIEW"}:
            has_explicit_section_headings = any(
                sec.heading_attr_tags
                and not (
                    sec.title
                    and re.search(r"internship\s+certificate|this\s+is\s+to\s+certify|\bdate\b", sec.title + " " + " ".join(sec.lines), re.IGNORECASE)
                    and set(sec.heading_attr_tags).issubset({"completion_duration"})
                )
                for sec in all_sections
            )
            has_pipe_tech = bool(attr_buckets.get("tech_stack"))
            if not has_explicit_section_headings and not has_pipe_tech and set(spec.requested_attributes).issubset(
                {"completion_duration", "education_metrics", "skills"}
            ):
                # Delegate unheaded resume/certificate metrics to StructuredOutputParser's specialized extractor
                return {}

            is_counting_q = bool(
                re.search(r"\b(?:how\s+many|count(?:\s+of)?|number\s+of)\b", spec.original_query, re.IGNORECASE)
            )
            is_compare_q = bool(
                re.search(r"\b(?:compare|comparison|contrast|versus|vs\.?)\b", spec.original_query, re.IGNORECASE)
            )

            # Multi-project comparison without a single named subject ("Compare the technologies used in two connected projects")
            if is_compare_q and not spec.subject:
                proj_secs = [s for s in all_sections if s.title and s.pipe_items]
                if len(proj_secs) >= 2:
                    lines_out = []
                    claims_cmp: List[Dict[str, Any]] = []
                    for ps in proj_secs[:4]:
                        stmt = f"{ps.title} uses {', '.join(ps.pipe_items)}."
                        lines_out.append(f"- **{ps.title}**: {', '.join(ps.pipe_items)}")
                        claims_cmp.append(
                            {
                                "claim_id": f"CLM-{len(claims_cmp) + 1:03d}",
                                "text": stmt,
                                "citations": [ps.chunk_id],
                            }
                        )
                    shared = set(proj_secs[0].pipe_items)
                    for ps in proj_secs[1:4]:
                        shared &= set(ps.pipe_items)
                    summary_line = (
                        f"Shared technologies across retrieved projects: {', '.join(sorted(shared))}."
                        if shared
                        else ""
                    )
                    if summary_line:
                        lines_out.append(summary_line)
                    conn_note = (
                        "Note: The retrieved documents do not explicitly describe which two projects are connected; "
                        "the documented project technology stacks found in the workspace are listed above."
                    )
                    if re.search(r"\bconnected\b", spec.original_query, re.IGNORECASE):
                        lines_out.append(conn_note)
                    return {
                        "answer": "\n".join(lines_out),
                        "status": "PARTIALLY_ANSWERED" if re.search(r"\bconnected\b", spec.original_query, re.IGNORECASE) else "ANSWERED",
                        "claims": claims_cmp,
                        "sub_question_answers": [],
                        "limitations": (
                            ["Documents do not explicitly state a 'connected' relationship between the projects."]
                            if re.search(r"\bconnected\b", spec.original_query, re.IGNORECASE)
                            else []
                        ),
                    }

            # Map project-scoped 'skills' queries ("How many skills are used in CXO OS?") to project tech_stack items cleanly
            if "skills" in spec.requested_attributes and not attr_buckets.get("skills") and attr_buckets.get("tech_stack"):
                attr_buckets["skills"] = list(attr_buckets["tech_stack"])

            available_items: List[Tuple[str, str]] = []
            missing_attr_names: List[str] = []

            for req_attr in spec.requested_attributes:
                entries = attr_buckets.get(req_attr) or []
                if entries:
                    available_items.extend(entries[:6])
                else:
                    disp = _ATTR_BY_KEY[req_attr].display_name.lower() if req_attr in _ATTR_BY_KEY else req_attr
                    missing_attr_names.append(disp)

            # Counting / aggregation synthesis grounded in enumerated evidence items
            if is_counting_q and available_items:
                counted_items: List[str] = []
                counted_cids: List[str] = []
                for txt_val, cid_val in available_items:
                    seg = txt_val.split(":", 1)[1] if ":" in txt_val else txt_val
                    for raw_tok in re.split(r",\s*(?:and\s+)?|\s+and\s+", seg.strip(" .")):
                        tok = raw_tok.strip(" .")
                        if tok and tok not in counted_items:
                            counted_items.append(tok)
                    if cid_val not in counted_cids:
                        counted_cids.append(cid_val)
                scope_noun = "items"
                if re.search(r"\bbackend\b", spec.original_query, re.IGNORECASE):
                    _BACKEND_HINTS = {
                        "node", "node.js", "express", "express.js", "mysql", "postgres", "postgresql",
                        "mongodb", "python", "fastapi", "django", "flask", "redis", "llm apis", "rest apis",
                        "java", "spring", "go", "graphql", "sql",
                    }
                    counted_items = [
                        it for it in counted_items
                        if it.lower() in _BACKEND_HINTS or any(bh in it.lower() for bh in _BACKEND_HINTS)
                    ]
                    scope_noun = "backend technologies"
                elif re.search(r"\bfrontend\b", spec.original_query, re.IGNORECASE):
                    _FRONTEND_HINTS = {
                        "react", "react.js", "next", "next.js", "vue", "vue.js", "angular",
                        "html", "css", "tailwind", "bootstrap", "javascript", "typescript", "redux",
                    }
                    counted_items = [
                        it for it in counted_items
                        if it.lower() in _FRONTEND_HINTS or any(fh in it.lower() for fh in _FRONTEND_HINTS)
                    ]
                    scope_noun = "frontend technologies"
                if counted_items:
                    subj_lbl = spec.subject or "the requested scope"
                    cnt = len(counted_items)
                    ans_txt = f"There are {cnt} documented {scope_noun} for {subj_lbl}: {', '.join(counted_items)}."
                    return {
                        "answer": ans_txt,
                        "status": "ANSWERED",
                        "claims": [{"claim_id": "CLM-001", "text": ans_txt, "citations": counted_cids[:3]}],
                        "sub_question_answers": [],
                        "limitations": [],
                    }

            # Check custom non-registry attribute terms too (e.g. "pricing" or "cgpa" if not matched in buckets)
            if not available_items:
                subj_txt = f" for {spec.subject}" if spec.subject else ""
                miss_txt = ", ".join(missing_attr_names) or "the requested details"
                return {
                    "answer": f"The uploaded documents do not contain {miss_txt} information{subj_txt}.",
                    "status": "INSUFFICIENT_EVIDENCE",
                    "claims": [],
                    "sub_question_answers": [],
                    "limitations": [f"Requested information not found in retrieved documents: {miss_txt}."],
                }

            # Enforce strict exclusion: double-check no excluded heading leaked into available_items
            final_prose = QueryScopeController._format_dynamic_answer(
                spec=spec,
                attr_buckets=attr_buckets,
                missing_attrs=missing_attr_names,
                ordered_general_lines=available_items,
            )
            claims: List[Dict[str, Any]] = []
            for text_val, cid in available_items:
                # For multi-item tech stack bullet list where single pipe item was split, format clean claim text
                clm_text = text_val if len(text_val) >= 12 else f"Technology used: {text_val}"
                claims.append(
                    {
                        "claim_id": f"CLM-{len(claims) + 1:03d}",
                        "text": clm_text,
                        "citations": [cid],
                    }
                )
            status = "PARTIALLY_ANSWERED" if missing_attr_names else "ANSWERED"
            lims = (
                [f"Not found in uploaded documents: {', '.join(missing_attr_names)}."]
                if missing_attr_names
                else []
            )
            return {
                "answer": final_prose,
                "status": status,
                "claims": claims,
                "sub_question_answers": [],
                "limitations": lims,
            }

        # Case 2: FULL_OVERVIEW -> include all available sections clearly structured
        if spec.scope_mode == "FULL_OVERVIEW":
            all_kept: List[Tuple[str, str]] = []
            for k in _CORE_PROJECT_ATTRS:
                all_kept.extend((attr_buckets.get(k) or [])[:4])
            # Include any general uncategorized lines if buckets were empty
            general_fallback: List[Tuple[str, str]] = []
            if not all_kept:
                for sec in all_sections:
                    if sec.pipe_items:
                        subj_lbl = sec.title or spec.subject or "the project"
                        general_fallback.append((f"{subj_lbl} uses {', '.join(sec.pipe_items)}.", sec.chunk_id))
                    for ln in sec.lines:
                        general_fallback.append((ln, sec.chunk_id))
                all_kept = general_fallback[:8]
            final_prose = QueryScopeController._format_dynamic_answer(
                spec=spec,
                attr_buckets=attr_buckets,
                missing_attrs=[],
                ordered_general_lines=all_kept,
            )
            claims = [
                {
                    "claim_id": f"CLM-{idx + 1:03d}",
                    "text": txt if len(txt) >= 12 else f"{txt} is included in the project.",
                    "citations": [cid],
                }
                for idx, (txt, cid) in enumerate(all_kept)
            ]
            return {
                "answer": final_prose,
                "status": "ANSWERED" if claims else "INSUFFICIENT_EVIDENCE",
                "claims": claims,
                "sub_question_answers": [],
                "limitations": [],
            }

        return {}
