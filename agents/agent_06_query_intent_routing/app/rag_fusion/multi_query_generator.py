"""Module 12.2: RAG-Fusion Multi-Query Generator (Structured LLM + Deterministic Synonym Expansion)."""
import re
from typing import Dict, List, Optional

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import DomainClassification
from agents.agent_06_query_intent_routing.app.schemas.decomposition import (
    QueryDecompositionResult,
    SubQuerySourceType,
)
from agents.agent_06_query_intent_routing.app.schemas.rag_fusion import GeneratedSearchQuery
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


_DOMAIN_SYNONYMS: Dict[str, List[str]] = {
    "remote": ["work-from-home", "offsite", "telework"],
    "work-from-home": ["remote", "wfh", "offsite"],
    "wfh": ["work-from-home", "remote work"],
    "controls": ["safeguards", "security policies", "requirements"],
    "security": ["cybersecurity", "data protection", "information security"],
    "authentication": ["access control", "identity verification", "MFA"],
    "leave": ["time off", "PTO", "vacation and sick leave"],
    "pto": ["paid time off", "leave entitlement"],
    "employees": ["staff", "workers", "personnel"],
    "revenue": ["income", "earnings", "sales performance"],
    "sla": ["service level agreement", "uptime commitment"],
    "nda": ["non-disclosure agreement", "confidentiality obligation"],
    "policy": ["guidelines", "corporate rules", "standard operating procedure"],
    "policies": ["guidelines", "rules", "procedures"],
}


class MultiQueryGenerator:
    """Generates semantically diverse retrieval formulations preserving dates, entities, and tenant scope."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.llm = llm_client or StructuredLLMClient(enabled=settings.USE_LLM_RAG_FUSION)

    def generate(
        self,
        *,
        query: str,
        security_context: AuthenticatedContext,
        domain_res: DomainClassification,
        decomp_res: QueryDecompositionResult,
    ) -> tuple[List[GeneratedSearchQuery], bool]:
        """Generates search queries (always including the original query). Returns (queries, fallback_applied)."""
        max_q = max(settings.RAG_FUSION_MIN_QUERIES, settings.RAG_FUSION_MAX_QUERIES)
        min_q = min(settings.RAG_FUSION_MIN_QUERIES, max_q)
        dom = domain_res.domain.value
        tenant_id = security_context.tenant_id

        # Identify target sub-queries eligible for retrieval expansion (skip SQL/API sub-queries)
        targets: List[tuple[Optional[str], str]] = []
        if decomp_res.decomposition_required and decomp_res.sub_queries:
            for sq in decomp_res.sub_queries:
                if sq.required_source_type in {SubQuerySourceType.DOCUMENT, SubQuerySourceType.MULTI_DOCUMENT}:
                    targets.append((sq.sub_query_id, sq.sub_query))
        if not targets:
            targets = [(None, query)]

        results: List[GeneratedSearchQuery] = []
        fallback_applied = False

        # Always retain the original query first
        orig_signals = RuleClassifier.extract_signals(query)
        results.append(
            GeneratedSearchQuery(
                query_id="RF-001",
                target_sub_query_id=None,
                query_text=query,
                is_original=True,
                generation_method="ORIGINAL",
                preserved_dates=orig_signals["years_or_versions"],
                domain=dom,
                tenant_id=tenant_id,
            )
        )

        # Generate diverse formulations via LLM (if available) or deterministic synonym/acronym expansion
        idx_counter = 2
        per_target_budget = max(1, (max_q - 1) // len(targets))

        for sub_id, target_q in targets:
            if len(results) >= max_q:
                break
            dates = RuleClassifier.extract_signals(target_q)["years_or_versions"] or orig_signals["years_or_versions"]
            generated_texts: List[tuple[str, str]] = []

            if self.llm.is_available:
                try:
                    llm_variants = self._generate_with_llm(target_q, dom, dates, per_target_budget)
                    generated_texts.extend((txt, "LLM_PARAPHRASE") for txt in llm_variants)
                except Exception:
                    fallback_applied = True

            if len(generated_texts) < per_target_budget:
                rule_variants = self._generate_deterministic_variants(target_q, dom, dates, per_target_budget + 2)
                generated_texts.extend(rule_variants)

            for text, method in generated_texts:
                if len(results) >= max_q:
                    break
                results.append(
                    GeneratedSearchQuery(
                        query_id=f"RF-{idx_counter:03d}",
                        target_sub_query_id=sub_id,
                        query_text=text,
                        is_original=False,
                        generation_method=method,
                        preserved_dates=dates,
                        domain=dom,
                        tenant_id=tenant_id,
                    )
                )
                idx_counter += 1

        # Ensure at least min_q distinct variants if possible
        if len(results) < min_q:
            extra_variants = self._generate_deterministic_variants(query, dom, orig_signals["years_or_versions"], min_q)
            for text, method in extra_variants:
                if len(results) >= max_q:
                    break
                results.append(
                    GeneratedSearchQuery(
                        query_id=f"RF-{idx_counter:03d}",
                        target_sub_query_id=None,
                        query_text=text,
                        is_original=False,
                        generation_method=method,
                        preserved_dates=orig_signals["years_or_versions"],
                        domain=dom,
                        tenant_id=tenant_id,
                    )
                )
                idx_counter += 1

        return results, fallback_applied

    def _generate_with_llm(self, query: str, domain: str, dates: List[str], count: int) -> List[str]:
        out = self.llm.generate_json(
            system_instruction=(
                f"Generate {count} semantically diverse enterprise search queries for RAG-Fusion in domain '{domain}'. "
                f"Must preserve dates/versions {dates} and original meaning. Do NOT alter scope or invent constraints. "
                "Return JSON: {\"queries\": [\"...\"]}."
            ),
            prompt=f"Original query: {query}",
            max_output_tokens=320,
        )
        if not out or not isinstance(out.get("queries"), list):
            return []
        return [str(q).strip() for q in out["queries"] if isinstance(q, str) and len(q.strip()) >= 4]

    @staticmethod
    def _generate_deterministic_variants(
        query: str,
        domain: str,
        dates: List[str],
        count: int,
    ) -> List[tuple[str, str]]:
        variants: List[tuple[str, str]] = []
        date_suffix = f" ({', '.join(dates)})" if dates and all(d not in query for d in dates) else ""

        # Variant 1: Synonym replacement / expansion
        replaced = query
        for term, alts in _DOMAIN_SYNONYMS.items():
            pat = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
            if pat.search(replaced):
                replaced = pat.sub(alts[0], replaced, count=1)
                break
        if replaced.lower() != query.lower():
            variants.append((f"{replaced}{date_suffix}".strip(), "SYNONYM_EXPANSION"))

        # Variant 2: Secondary synonym or acronym expansion
        alt_replaced = query
        for term, alts in _DOMAIN_SYNONYMS.items():
            if len(alts) > 1:
                pat = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
                if pat.search(alt_replaced):
                    alt_replaced = pat.sub(alts[1], alt_replaced, count=1)
                    break
        if alt_replaced.lower() not in {query.lower(), replaced.lower()}:
            variants.append((f"{alt_replaced}{date_suffix}".strip(), "ACRONYM_EXPANSION"))

        # Variant 3 & 4: Domain-anchored search formulations preserving original terms & dates
        core_clause = re.sub(r"^(what\s+(?:are|is)\s+(?:our|the)?|how\s+do|explain)\s+", "", query.strip(" ?!."), flags=re.IGNORECASE)
        if domain not in {"GENERAL", "UNKNOWN"}:
            variants.append((f"{domain} documentation and rules regarding {core_clause}{date_suffix}".strip(), "RULE_REFORMULATION"))
        variants.append((f"Company guidelines, requirements, and compliance details for {core_clause}{date_suffix}".strip(), "RULE_REFORMULATION"))

        return variants[:count]
