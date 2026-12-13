"""Module 6: Multi-Document Requirement Detector."""
import re
from typing import List

from agents.agent_06_query_intent_routing.app.classifiers.rule_classifier import RuleClassifier
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    DomainClassification,
    IntentClassification,
    IntentType,
    MultiDocumentRequirement,
    RetrievalRequirement,
)


_DOC_TYPE_RE = re.compile(
    r"\b(policy|policies|contract|contracts|invoice|invoices|report|reports|handbook|manual|sop|agreement)\b",
    re.IGNORECASE,
)


class MultiDocumentDetector:
    """Detects whether synthesis requires multiple documents or document versions."""

    @staticmethod
    def detect(
        *,
        query: str,
        intent_res: IntentClassification,
        domain_res: DomainClassification,
        retrieval_req: RetrievalRequirement,
    ) -> MultiDocumentRequirement:
        if not retrieval_req.requires_document_retrieval:
            return MultiDocumentRequirement(
                requires_multiple_documents=False,
                estimated_document_scope=0,
                scope_type="none",
                requires_parallel_retrieval=False,
                requires_evidence_aggregation=False,
                requires_source_attribution=False,
                confidence=0.95,
                reason="Document retrieval is not required.",
            )

        signals = RuleClassifier.extract_signals(query)
        years = signals["years_or_versions"]
        doc_types = list(dict.fromkeys(dt.upper().rstrip("S") if dt.lower().endswith("s") and dt.lower() != "policies" else ("POLICY" if dt.lower() == "policies" else dt.upper()) for dt in _DOC_TYPE_RE.findall(query)))

        target_domains = [domain_res.domain.value]
        for alt in domain_res.alternative_domains:
            if alt.confidence >= 0.88 and alt.domain not in target_domains:
                target_domains.append(alt.domain)

        cross_domain = (
            bool(re.search(r"\bacross\s+(?:different\s+)?departments?\b", query, re.IGNORECASE))
            or (
                len(target_domains) > 1
                and bool(re.search(r"\b(and|vs\.?|versus|compare|between)\b", query, re.IGNORECASE))
            )
        )
        multi_version = len({y.lower() for y in years}) >= 2
        broad_corpus = bool(re.search(r"\b(all\s+documents|all\s+policies|every\s+policy|multiple)\b", query, re.IGNORECASE))
        is_comparison = intent_res.intent == IntentType.COMPARISON or signals["has_comparison"]

        requires_multi = bool(
            signals["has_multi_doc_signal"]
            or is_comparison
            or multi_version
            or cross_domain
            or broad_corpus
            or "policies" in query.lower()
            or "documents" in query.lower()
        )

        if not requires_multi:
            return MultiDocumentRequirement(
                requires_multiple_documents=False,
                estimated_document_scope=1,
                scope_type="single",
                target_domains=target_domains,
                date_or_version_markers=years,
                document_types=doc_types,
                requires_parallel_retrieval=False,
                requires_evidence_aggregation=False,
                requires_source_attribution=True,
                confidence=0.86,
                reason="Single-document retrieval scope is sufficient.",
            )

        scope_type = (
            "cross_domain"
            if cross_domain
            else ("multi_version" if multi_version else "multi_document")
        )
        estimated_scope = max(2, len(years), len(target_domains), 3 if broad_corpus else 2)

        return MultiDocumentRequirement(
            requires_multiple_documents=True,
            estimated_document_scope=estimated_scope,
            scope_type=scope_type,
            target_domains=target_domains,
            date_or_version_markers=years,
            document_types=doc_types or ["DOCUMENT"],
            requires_parallel_retrieval=True,
            requires_evidence_aggregation=True,
            requires_source_attribution=True,
            confidence=0.92,
            reason=f"Detected {scope_type} scope requiring parallel retrieval and source-attributed aggregation.",
        )
