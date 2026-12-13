"""Module 11.2: Rule + Context + Structured-LLM Sub-Query Generator (bounded recursive)."""
import re
from typing import Any, List, Optional

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.config.settings import settings
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    APIToolRequirement,
    ConversationSignal,
    DatabaseRequirement,
    DomainClassification,
    IntentClassification,
)
from agents.agent_06_query_intent_routing.app.schemas.decomposition import (
    SubQuery,
    SubQuerySourceType,
)
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.services.llm_helper import StructuredLLMClient


_LIST_OF_TOPICS_RE = re.compile(
    r"^(?P<prefix>explain|summarize|describe|list|what\s+are(?:\s+our)?|compare)\s+"
    r"(?P<item1>[a-zA-Z0-9\- ]{2,40}),\s+(?P<item2>[a-zA-Z0-9\- ]{2,40}),?\s+and\s+"
    r"(?P<item3>[a-zA-Z0-9\- ]{2,50}?)(?P<suffix>\s+(?:policies|policy|procedures|rules|guidelines|processes))?[.?!]*$",
    re.IGNORECASE,
)


class SubQueryGenerator:
    """Generates candidate sub-queries while enforcing server-verified identity inheritance."""

    def __init__(self, llm_client: Optional[StructuredLLMClient] = None):
        self.llm = llm_client or StructuredLLMClient(enabled=settings.USE_LLM_DECOMPOSITION)

    def generate(
        self,
        *,
        request_id: str,
        query: str,
        security_context: AuthenticatedContext,
        intent_res: IntentClassification,
        domain_res: DomainClassification,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        conv_signal: ConversationSignal,
        kb_candidates: Optional[List[str]] = None,
        depth: int = 1,
    ) -> tuple[List[SubQuery], str]:
        effective_query = conv_signal.reconstructed_query or query
        kb_list = list(kb_candidates or [])

        # 1. Try LLM-assisted decomposition for rich complex phrasing (if configured & available)
        if self.llm.is_available and depth <= settings.QUERY_DECOMPOSITION_MAX_DEPTH:
            llm_subs = self._generate_with_llm(
                request_id=request_id,
                query=effective_query,
                security_context=security_context,
                domain_res=domain_res,
                kb_list=kb_list,
                depth=depth,
            )
            if llm_subs:
                return llm_subs, "HYBRID"

        # 2. Deterministic rule-based decomposition
        subs = self._generate_by_rules(
            request_id=request_id,
            query=effective_query,
            security_context=security_context,
            intent_res=intent_res,
            domain_res=domain_res,
            db_req=db_req,
            api_req=api_req,
            kb_list=kb_list,
            depth=depth,
        )

        # Controlled bounded recursive refinement (depth < max_depth)
        if depth < settings.QUERY_DECOMPOSITION_MAX_DEPTH and len(subs) == 1 and "?" in subs[0].sub_query[:-1]:
            nested, _ = self.generate(
                request_id=request_id,
                query=subs[0].sub_query,
                security_context=security_context,
                intent_res=intent_res,
                domain_res=domain_res,
                db_req=db_req,
                api_req=api_req,
                conv_signal=conv_signal,
                kb_candidates=kb_list,
                depth=depth + 1,
            )
            if len(nested) > 1:
                return nested, "RECURSIVE"

        return subs, "RULE_BASED"

    def _generate_by_rules(
        self,
        *,
        request_id: str,
        query: str,
        security_context: AuthenticatedContext,
        intent_res: IntentClassification,
        domain_res: DomainClassification,
        db_req: DatabaseRequirement,
        api_req: APIToolRequirement,
        kb_list: List[str],
        depth: int,
    ) -> List[SubQuery]:
        signals = RuleClassifier.extract_signals(query)
        dom = domain_res.domain.value
        subdom = domain_res.subdomain
        tenant_id = security_context.tenant_id
        user_id = security_context.user_id

        # Case A: Hybrid SQL/API + Document query
        if (db_req.requires_database_query or api_req.requires_api_call) and signals["has_doc_signal"]:
            subs: List[SubQuery] = [
                SubQuery(
                    sub_query_id="SQ-001",
                    original_query_id=request_id,
                    sub_query=f"Retrieve relevant {dom} policy and document rules for: {query}",
                    intent="INFORMATION_RETRIEVAL",
                    domain=dom,
                    subdomain=subdom,
                    expected_information=f"Authoritative {dom} document guidelines",
                    required_source_type=SubQuerySourceType.DOCUMENT,
                    knowledge_base_candidates=kb_list,
                    dependencies=[],
                    execution_priority=1,
                    depth=depth,
                    tenant_id=tenant_id,
                    user_id=user_id,
                )
            ]
            if db_req.requires_database_query:
                subs.append(
                    SubQuery(
                        sub_query_id="SQ-002",
                        original_query_id=request_id,
                        sub_query=f"Query structured {db_req.entity or 'enterprise'} metrics for: {query}",
                        intent="STRUCTURED_DATA_QUERY",
                        domain=dom,
                        subdomain=subdom,
                        expected_information=f"Structured {db_req.entity or 'database'} metric results",
                        required_source_type=SubQuerySourceType.DATABASE,
                        knowledge_base_candidates=[],
                        dependencies=[],
                        execution_priority=1,
                        depth=depth,
                        tenant_id=tenant_id,
                        user_id=user_id,
                    )
                )
            if api_req.requires_api_call:
                subs.append(
                    SubQuery(
                        sub_query_id=f"SQ-00{len(subs) + 1}",
                        original_query_id=request_id,
                        sub_query=f"Execute authorized API check ({api_req.action_type}) for: {query}",
                        intent="ACTION_REQUEST",
                        domain=dom,
                        subdomain=subdom,
                        expected_information="Live service response",
                        required_source_type=SubQuerySourceType.API,
                        dependencies=[],
                        execution_priority=1,
                        depth=depth,
                        tenant_id=tenant_id,
                        user_id=user_id,
                    )
                )
            parent_ids = [s.sub_query_id for s in subs]
            subs.append(
                SubQuery(
                    sub_query_id=f"SQ-00{len(subs) + 1}",
                    original_query_id=request_id,
                    sub_query=f"Synthesize document policy evidence and structured data findings for: {query}",
                    intent=intent_res.intent.value,
                    domain=dom,
                    subdomain=subdom,
                    expected_information="Combined cross-source answer",
                    required_source_type=SubQuerySourceType.HYBRID,
                    knowledge_base_candidates=kb_list,
                    dependencies=parent_ids,
                    execution_priority=2,
                    depth=depth,
                    tenant_id=tenant_id,
                    user_id=user_id,
                )
            )
            return subs

        # Case B: Multi-version / multi-year comparison (e.g., 2024 and 2025 leave policies)
        years = signals["years_or_versions"]
        if signals["has_comparison"] and len(years) >= 2:
            # Strip trailing explanation clause to focus retrieval target
            topic_clean = re.sub(r"\band\s+explain.*$", "", query, flags=re.IGNORECASE).strip()
            topic_clean = re.sub(r"\bcompare\s+(?:our|the)?\b", "", topic_clean, flags=re.IGNORECASE).strip()
            subs = []
            for idx, yr in enumerate(years[:4], start=1):
                subs.append(
                    SubQuery(
                        sub_query_id=f"SQ-{idx:03d}",
                        original_query_id=request_id,
                        sub_query=f"Retrieve the {yr} policy details related to {topic_clean or query}",
                        intent="INFORMATION_RETRIEVAL",
                        domain=dom,
                        subdomain=subdom,
                        expected_information=f"{yr} rules, entitlements, and policy specifications",
                        required_source_type=SubQuerySourceType.DOCUMENT,
                        knowledge_base_candidates=kb_list,
                        dependencies=[],
                        execution_priority=1,
                        depth=depth,
                        tenant_id=tenant_id,
                        user_id=user_id,
                    )
                )
            dep_ids = [s.sub_query_id for s in subs]
            subs.append(
                SubQuery(
                    sub_query_id=f"SQ-{len(subs) + 1:03d}",
                    original_query_id=request_id,
                    sub_query=f"Identify major changes and differences across {', '.join(years[:4])} for: {query}",
                    intent="COMPARISON",
                    domain=dom,
                    subdomain=subdom,
                    expected_information=f"Differences and changes across {', '.join(years[:4])}",
                    required_source_type=SubQuerySourceType.MULTI_DOCUMENT,
                    knowledge_base_candidates=kb_list,
                    dependencies=dep_ids,
                    execution_priority=2,
                    depth=depth,
                    tenant_id=tenant_id,
                    user_id=user_id,
                )
            )
            return subs

        # Case C: Explicit "Compare X and Y" (without distinct years)
        comp_match = re.search(r"\bcompare\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+?)(?:\s+and\s+explain.*)?[.?!]*$", query, re.IGNORECASE)
        if comp_match:
            left = comp_match.group(1).strip()
            right = comp_match.group(2).strip()
            return [
                SubQuery(
                    sub_query_id="SQ-001",
                    original_query_id=request_id,
                    sub_query=f"Retrieve policy and factual details for {left}",
                    intent="INFORMATION_RETRIEVAL",
                    domain=dom,
                    subdomain=subdom,
                    expected_information=f"Details regarding {left}",
                    required_source_type=SubQuerySourceType.DOCUMENT,
                    knowledge_base_candidates=kb_list,
                    dependencies=[],
                    execution_priority=1,
                    depth=depth,
                    tenant_id=tenant_id,
                    user_id=user_id,
                ),
                SubQuery(
                    sub_query_id="SQ-002",
                    original_query_id=request_id,
                    sub_query=f"Retrieve policy and factual details for {right}",
                    intent="INFORMATION_RETRIEVAL",
                    domain=dom,
                    subdomain=subdom,
                    expected_information=f"Details regarding {right}",
                    required_source_type=SubQuerySourceType.DOCUMENT,
                    knowledge_base_candidates=kb_list,
                    dependencies=[],
                    execution_priority=1,
                    depth=depth,
                    tenant_id=tenant_id,
                    user_id=user_id,
                ),
                SubQuery(
                    sub_query_id="SQ-003",
                    original_query_id=request_id,
                    sub_query=f"Compare {left} and {right} and summarize key differences",
                    intent="COMPARISON",
                    domain=dom,
                    subdomain=subdom,
                    expected_information=f"Structured comparison of {left} and {right}",
                    required_source_type=SubQuerySourceType.MULTI_DOCUMENT,
                    knowledge_base_candidates=kb_list,
                    dependencies=["SQ-001", "SQ-002"],
                    execution_priority=2,
                    depth=depth,
                    tenant_id=tenant_id,
                    user_id=user_id,
                ),
            ]

        # Case D: Comma-separated topics ("Explain recruitment, onboarding, and employee retention policies.")
        list_match = _LIST_OF_TOPICS_RE.match(query.strip())
        if list_match:
            suffix = (list_match.group("suffix") or "").strip()
            items = [
                list_match.group("item1").strip(),
                list_match.group("item2").strip(),
                list_match.group("item3").strip(),
            ]
            subs = []
            for idx, item in enumerate(items, start=1):
                phrase = f"{item} {suffix}".strip() if suffix and suffix.lower() not in item.lower() else item
                subs.append(
                    SubQuery(
                        sub_query_id=f"SQ-{idx:03d}",
                        original_query_id=request_id,
                        sub_query=f"Retrieve details about {phrase}",
                        intent="INFORMATION_RETRIEVAL",
                        domain=dom,
                        subdomain=subdom,
                        expected_information=f"Policies and guidelines covering {phrase}",
                        required_source_type=SubQuerySourceType.DOCUMENT,
                        knowledge_base_candidates=kb_list,
                        dependencies=[],
                        execution_priority=1,
                        depth=depth,
                        tenant_id=tenant_id,
                        user_id=user_id,
                    )
                )
            return subs

        # Case E: Multiple explicit questions separated by '?' or ';'
        parts = [p.strip() for p in re.split(r"[?;]+", query) if len(p.strip()) >= 5]
        if len(parts) >= 2:
            return [
                SubQuery(
                    sub_query_id=f"SQ-{idx:03d}",
                    original_query_id=request_id,
                    sub_query=part if part.endswith("?") else f"{part}?",
                    intent=intent_res.intent.value,
                    domain=dom,
                    subdomain=subdom,
                    expected_information=f"Answer to sub-question {idx}",
                    required_source_type=SubQuerySourceType.DOCUMENT,
                    knowledge_base_candidates=kb_list,
                    dependencies=[],
                    execution_priority=1,
                    depth=depth,
                    tenant_id=tenant_id,
                    user_id=user_id,
                )
                for idx, part in enumerate(parts[: settings.QUERY_DECOMPOSITION_MAX_SUBQUERIES], start=1)
            ]

        # Fallback: single atomic query
        return [
            SubQuery(
                sub_query_id="SQ-001",
                original_query_id=request_id,
                sub_query=query,
                intent=intent_res.intent.value,
                domain=dom,
                subdomain=subdom,
                expected_information="Direct answer to query",
                required_source_type=SubQuerySourceType.DOCUMENT,
                knowledge_base_candidates=kb_list,
                dependencies=[],
                execution_priority=1,
                depth=depth,
                tenant_id=tenant_id,
                user_id=user_id,
            )
        ]

    def _generate_with_llm(
        self,
        *,
        request_id: str,
        query: str,
        security_context: AuthenticatedContext,
        domain_res: DomainClassification,
        kb_list: List[str],
        depth: int,
    ) -> Optional[List[SubQuery]]:
        out = self.llm.generate_json(
            system_instruction=(
                "Decompose the complex enterprise query into minimal atomic sub-queries. "
                "Preserve all dates, versions, and entities. Specify dependencies using sub_query_id (e.g. ['SQ-001']). "
                "Return JSON: {\"sub_queries\": [{\"sub_query_id\": \"SQ-001\", \"sub_query\": \"...\", "
                "\"intent\": \"INFORMATION_RETRIEVAL|COMPARISON|STRUCTURED_DATA_QUERY\", \"domain\": \"...\", "
                "\"subdomain\": \"...\", \"expected_information\": \"...\", "
                "\"required_source_type\": \"DOCUMENT|MULTI_DOCUMENT|DATABASE|API|HYBRID\", \"dependencies\": []}]}."
            ),
            prompt=f"Default domain: {domain_res.domain.value}\nQuery: {query}",
            max_output_tokens=650,
        )
        if not out or not isinstance(out.get("sub_queries"), list):
            return None

        parsed: List[SubQuery] = []
        for idx, item in enumerate(out["sub_queries"][: settings.QUERY_DECOMPOSITION_MAX_SUBQUERIES], start=1):
            if not isinstance(item, dict) or not str(item.get("sub_query") or "").strip():
                continue
            src_raw = str(item.get("required_source_type") or "DOCUMENT").upper()
            try:
                src_type = SubQuerySourceType(src_raw)
            except ValueError:
                src_type = SubQuerySourceType.DOCUMENT

            # SECURITY: force tenant_id & user_id from trusted context, ignoring any LLM field
            parsed.append(
                SubQuery(
                    sub_query_id=str(item.get("sub_query_id") or f"SQ-{idx:03d}"),
                    original_query_id=request_id,
                    sub_query=str(item["sub_query"]).strip(),
                    intent=str(item.get("intent") or "INFORMATION_RETRIEVAL").upper(),
                    domain=str(item.get("domain") or domain_res.domain.value).upper(),
                    subdomain=str(item.get("subdomain") or domain_res.subdomain or "") or None,
                    expected_information=str(item.get("expected_information") or "")[:950],
                    required_source_type=src_type,
                    knowledge_base_candidates=kb_list,
                    dependencies=[str(d) for d in (item.get("dependencies") or []) if str(d).strip()],
                    execution_priority=1 if not item.get("dependencies") else 2,
                    depth=depth,
                    tenant_id=security_context.tenant_id,
                    user_id=security_context.user_id,
                )
            )
        return parsed if len(parsed) >= 2 else None
