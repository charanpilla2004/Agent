"""Module 3: Hybrid Domain and Subdomain Classifier.
Combines metadata keyword rules, embedding similarity, conversation context,
and optional LLM semantic refinement with extensible taxonomy definitions.
"""
import math
import re
from typing import Dict, List, Optional, Tuple

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import load_domain_taxonomy
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    BusinessDomain,
    ClassificationMethod,
    ConversationSignal,
    DomainAlternative,
    DomainClassification,
)
from agents.agent_06_query_intent_routing.app.schemas.request import ConversationTurn
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


_SUBDOMAIN_HINTS: Dict[str, Dict[str, List[str]]] = {
    "HR": {
        "LEAVE_MANAGEMENT": ["leave", "vacation", "pto", "sick leave", "casual leave", "maternity", "paternity", "holiday"],
        "ATTENDANCE": ["attendance", "shift", "timesheet", "overtime", "check-in", "absent"],
        "COMPENSATION": ["salary", "payroll", "compensation", "bonus", "benefits", "increment"],
        "RECRUITMENT": ["recruitment", "hiring", "candidate", "resume", "interview", "onboarding"],
        "EMPLOYEE_POLICIES": ["employee policy", "handbook", "work from home", "remote work", "wfh", "code of conduct", "hr policy", "retention"],
        "PERFORMANCE_MANAGEMENT": ["appraisal", "performance", "kpi", "okr", "review cycle"],
    },
    "FINANCE": {
        "REVENUE": ["revenue", "sales revenue", "arr", "mrr", "income", "earnings"],
        "EXPENSES": ["expense", "expenses", "reimbursement", "travel cost", "spend"],
        "CASH_FLOW": ["cash flow", "liquidity", "working capital", "burn rate"],
        "BUDGETING": ["budget", "budgeting", "forecast", "allocation"],
        "TAXATION": ["tax", "taxation", "gst", "vat", "tds", "withholding"],
        "FINANCIAL_REPORTING": ["balance sheet", "income statement", "p&l", "ebitda", "financial report", "audit", "invoice"],
    },
    "TECHNOLOGY": {
        "SECURITY": ["security", "password", "authentication", "encryption", "cybersecurity", "mfa", "access", "remote access", "firewall"],
        "ARCHITECTURE": ["architecture", "microservice", "rag", "llm", "vector", "chromadb"],
        "INFRASTRUCTURE": ["kubernetes", "docker", "server", "cloud", "aws", "gcp", "devops"],
        "DATA_ENGINEERING": ["database", "sql", "etl", "pipeline", "warehouse"],
    },
    "COMPLIANCE": {
        "DATA_PRIVACY": ["gdpr", "hipaa", "pii", "redaction", "data protection", "privacy"],
        "SOC2": ["soc2", "soc 2"],
        "ISO27001": ["iso27001", "iso 27001"],
        "INTERNAL_AUDIT": ["audit", "governance", "policy compliance", "retention"],
    },
    "LEGAL": {
        "CONTRACTS": ["contract", "agreement", "msa", "clause", "terms and conditions"],
        "NDA": ["nda", "non-disclosure", "confidentiality agreement"],
        "DISPUTES": ["dispute", "arbitration", "jurisdiction", "governing law", "liability"],
    },
}


def _cosine_ngram_sim(text_a: str, text_b: str) -> float:
    """Fast deterministic character-3gram + token cosine similarity for domain prototype matching."""
    def _vec(txt: str) -> Dict[str, float]:
        counts: Dict[str, float] = {}
        clean = re.sub(r"\s+", " ", txt.lower()).strip()
        for tok in re.findall(r"[a-z0-9]{2,}", clean):
            counts[tok] = counts.get(tok, 0.0) + 1.5
            for i in range(max(0, len(tok) - 2)):
                tri = f"~{tok[i:i+3]}"
                counts[tri] = counts.get(tri, 0.0) + 0.5
        return counts

    va, vb = _vec(text_a), _vec(text_b)
    if not va or not vb:
        return 0.0
    dot = sum(val * vb.get(k, 0.0) for k, val in va.items())
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class DomainClassifier:
    """Identifies BusinessDomain & configurable Subdomain via hybrid strategies."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.taxonomy = load_domain_taxonomy()
        self.llm = llm_client or StructuredLLMClient(enabled=settings.USE_LLM_CLASSIFICATION)

    def classify(
        self,
        query: str,
        conversation_signal: ConversationSignal,
        history: Optional[List[ConversationTurn]] = None,
    ) -> DomainClassification:
        if conversation_signal.is_greeting or (
            conversation_signal.is_conversational_only and not conversation_signal.is_follow_up
        ):
            return DomainClassification(
                domain=BusinessDomain.GENERAL,
                subdomain="OVERVIEW",
                confidence=0.95,
                classification_method=ClassificationMethod.RULE_BASED,
            )

        effective_query = conversation_signal.reconstructed_query or query
        q_low = effective_query.lower()

        # A. Keyword / Metadata rule scoring
        rule_scores: Dict[str, float] = {}
        for dom_name, spec in self.taxonomy.items():
            hits = 0.0
            for kw in spec.get("keywords", []):
                if re.search(rf"\b{re.escape(kw.lower())}\b", q_low):
                    hits += 1.5 if " " in kw else 1.0
            if hits > 0:
                rule_scores[dom_name] = min(0.97, 0.58 + 0.09 * hits)

        # C. Prototype embedding similarity (when enabled)
        emb_scores: Dict[str, float] = {}
        if settings.USE_EMBEDDING_DOMAIN_MATCHING:
            for dom_name, spec in self.taxonomy.items():
                if dom_name == "GENERAL":
                    continue
                proto = f"{dom_name} {' '.join(spec.get('subdomains', []))} {' '.join(spec.get('keywords', [])[:18])}"
                sim = _cosine_ngram_sim(effective_query, proto)
                if sim >= 0.14:
                    emb_scores[dom_name] = min(0.88, 0.45 + sim * 1.1)

        # Combine rule + embedding scores
        combined: Dict[str, Tuple[float, ClassificationMethod]] = {}
        all_doms = set(rule_scores.keys()) | set(emb_scores.keys())
        for dom in all_doms:
            r = rule_scores.get(dom, 0.0)
            e = emb_scores.get(dom, 0.0)
            if r > 0 and e > 0:
                combined[dom] = (round(min(0.98, 0.7 * r + 0.3 * e + 0.05), 3), ClassificationMethod.HYBRID)
            elif r > 0:
                combined[dom] = (round(r, 3), ClassificationMethod.RULE_BASED)
            else:
                combined[dom] = (round(e, 3), ClassificationMethod.EMBEDDING_SIMILARITY)

        # D. Conversation context fallback for follow-up queries
        if not combined and conversation_signal.inherited_domain:
            dom = conversation_signal.inherited_domain
            sub = self._detect_subdomain(dom, effective_query)
            return DomainClassification(
                domain=self._to_enum(dom),
                subdomain=sub,
                confidence=0.84,
                classification_method=ClassificationMethod.CONVERSATION_CONTEXT,
            )

        # B. Optional LLM semantic classification when uncertain
        best_score = max((v[0] for v in combined.values()), default=0.0)
        if self.llm.is_available and best_score < 0.80:
            llm_dom, llm_sub, llm_conf = self._classify_with_llm(effective_query)
            if llm_dom and llm_dom != "UNKNOWN":
                prev = combined.get(llm_dom, (0.0, ClassificationMethod.LLM_SEMANTIC))[0]
                combined[llm_dom] = (
                    round(max(prev, llm_conf), 3),
                    ClassificationMethod.HYBRID if prev > 0 else ClassificationMethod.LLM_SEMANTIC,
                )
                ranked = sorted(combined.items(), key=lambda x: x[1][0], reverse=True)
                top_dom, (top_conf, top_method) = ranked[0]
                alts = [
                    DomainAlternative(domain=d, subdomain=self._detect_subdomain(d, effective_query), confidence=c)
                    for d, (c, _) in ranked[1:4]
                ]
                return DomainClassification(
                    domain=self._to_enum(top_dom),
                    subdomain=llm_sub or self._detect_subdomain(top_dom, effective_query),
                    confidence=top_conf,
                    classification_method=top_method,
                    alternative_domains=alts,
                )

        if not combined:
            return DomainClassification(
                domain=BusinessDomain.UNKNOWN,
                subdomain=None,
                confidence=0.42,
                classification_method=ClassificationMethod.FALLBACK,
            )

        ranked = sorted(combined.items(), key=lambda x: x[1][0], reverse=True)
        top_dom, (top_conf, top_method) = ranked[0]
        alts = [
            DomainAlternative(domain=d, subdomain=self._detect_subdomain(d, effective_query), confidence=c)
            for d, (c, _) in ranked[1:4]
        ]
        return DomainClassification(
            domain=self._to_enum(top_dom),
            subdomain=self._detect_subdomain(top_dom, effective_query),
            confidence=top_conf,
            classification_method=top_method,
            alternative_domains=alts,
        )

    def _detect_subdomain(self, domain_name: str, query: str) -> Optional[str]:
        q_low = query.lower()
        hints = _SUBDOMAIN_HINTS.get(domain_name, {})
        best_sub: Optional[str] = None
        best_hits = 0
        for sub, kws in hints.items():
            hits = sum(1 for kw in kws if kw in q_low)
            if hits > best_hits:
                best_hits = hits
                best_sub = sub
        if best_sub:
            return best_sub
        subs = self.taxonomy.get(domain_name, {}).get("subdomains", [])
        return subs[0] if subs else None

    @staticmethod
    def _to_enum(domain_name: str) -> BusinessDomain:
        try:
            return BusinessDomain(domain_name.upper())
        except ValueError:
            return BusinessDomain.UNKNOWN

    def _classify_with_llm(self, query: str) -> tuple[Optional[str], Optional[str], float]:
        domains = list(self.taxonomy.keys()) + ["UNKNOWN"]
        out = self.llm.generate_json(
            system_instruction=(
                f"Classify the enterprise query into one domain from {domains} and an optional subdomain. "
                "Return JSON: {\"domain\": \"...\", \"subdomain\": \"...\", \"confidence\": 0.0-1.0}."
            ),
            prompt=f"Query: {query}",
            max_output_tokens=160,
        )
        if not out:
            return None, None, 0.0
        dom = str(out.get("domain", "UNKNOWN")).upper()
        sub = out.get("subdomain")
        conf = min(1.0, max(0.0, float(out.get("confidence", 0.72))))
        return dom, (str(sub).upper() if sub else None), conf
