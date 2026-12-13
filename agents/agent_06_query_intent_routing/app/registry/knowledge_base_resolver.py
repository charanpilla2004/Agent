"""Module 8: Tenant Knowledge Base Resolver connecting classification to authorized documents."""
from collections import defaultdict
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.registry.document_resolver import DocumentResolver
from agents.agent_06_query_intent_routing.app.registry.metadata_registry_client import MetadataRegistryClient
from agents.agent_06_query_intent_routing.app.schemas.classification import (
    BusinessDomain,
    DomainClassification,
    MultiDocumentRequirement,
)
from agents.agent_06_query_intent_routing.app.schemas.request import AuthenticatedContext
from agents.agent_06_query_intent_routing.app.schemas.routing import (
    KnowledgeBaseCandidate,
    KnowledgeBaseResolution,
)


class KnowledgeBaseResolver:
    """Resolves authorized tenant knowledge bases and active indexed documents."""

    def __init__(
        self,
        db_session: Optional[Session] = None,
        registry_client: Optional[MetadataRegistryClient] = None,
    ):
        self.registry = registry_client or MetadataRegistryClient(db_session=db_session)

    def resolve(
        self,
        *,
        security_context: AuthenticatedContext,
        domain_res: DomainClassification,
        multi_doc_req: MultiDocumentRequirement,
        requested_document_id: Optional[str] = None,
    ) -> KnowledgeBaseResolution:
        raw_records = self.registry.list_tenant_records(security_context.tenant_id)
        if not raw_records:
            return KnowledgeBaseResolution(
                tenant_id=security_context.tenant_id,
                has_indexed_documents=False,
                confidence=0.35,
                fallback_reason="NO_TENANT_DOCUMENTS",
            )

        authorized_docs, excluded_unauth, excluded_inactive = DocumentResolver.filter_authorized_documents(
            records=raw_records,
            security_context=security_context,
            requested_document_id=requested_document_id,
            target_document_types=multi_doc_req.document_types,
        )

        if not authorized_docs:
            reason = (
                "NO_AUTHORIZED_DOCUMENTS"
                if excluded_unauth > 0
                else ("NO_INDEXED_DOCUMENTS" if excluded_inactive > 0 else "NO_MATCHING_KNOWLEDGE_BASE")
            )
            return KnowledgeBaseResolution(
                tenant_id=security_context.tenant_id,
                has_indexed_documents=False,
                excluded_unauthorized_count=excluded_unauth,
                excluded_inactive_or_unindexed_count=excluded_inactive,
                confidence=0.30,
                fallback_reason=reason,
            )

        # Group authorized documents by knowledge_base_id and rank against predicted domain/subdomain
        kb_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for doc in authorized_docs:
            kb_id = str(doc.get("knowledge_base_id") or f"KB-{doc.get('domain', 'GENERAL')}-001")
            kb_groups[kb_id].append(doc)

        predicted_dom = domain_res.domain.value
        predicted_sub = (domain_res.subdomain or "").upper()

        candidates: List[KnowledgeBaseCandidate] = []
        for kb_id, docs in kb_groups.items():
            kb_domains = {str(d.get("domain") or "GENERAL").upper() for d in docs}
            kb_subs = {str(d.get("subdomain") or "").upper() for d in docs if d.get("subdomain")}
            kb_dom = predicted_dom if predicted_dom in kb_domains else str(docs[0].get("domain") or "GENERAL").upper()
            kb_sub = predicted_sub if predicted_sub and predicted_sub in kb_subs else (str(docs[0].get("subdomain") or "").upper() or None)
            v_coll = str(docs[0].get("vector_collection") or "rag_chunks_bge_small_v1")

            score = 0.55
            if predicted_dom in {BusinessDomain.GENERAL.value, BusinessDomain.UNKNOWN.value}:
                score = 0.78
            elif predicted_dom in kb_domains:
                score = 0.92
                if predicted_sub and predicted_sub in kb_subs:
                    score = 0.98
            elif "GENERAL" in kb_domains:
                score = 0.72
            else:
                score = 0.45

            candidates.append(
                KnowledgeBaseCandidate(
                    knowledge_base_id=kb_id,
                    domain=kb_dom,
                    subdomain=kb_sub,
                    vector_collection=v_coll,
                    document_ids=[str(d["document_id"]) for d in docs],
                    document_types=sorted({str(d.get("document_type") or "GENERAL") for d in docs}),
                    active_document_count=len(docs),
                    match_score=score,
                )
            )

        candidates.sort(key=lambda c: c.match_score, reverse=True)

        # Select matching KBs (>= 0.70 when domain matches exist; otherwise keep all authorized tenant KBs as safe scope)
        strong_matches = [c for c in candidates if c.match_score >= 0.70]
        selected = strong_matches or candidates

        selected_kb_ids = [c.knowledge_base_id for c in selected]
        selected_doc_ids = [did for c in selected for did in c.document_ids]
        collections = list(dict.fromkeys(c.vector_collection for c in selected))

        top_score = selected[0].match_score if selected else 0.5
        fallback_reason = None
        if not strong_matches and predicted_dom not in {"GENERAL", "UNKNOWN"}:
            fallback_reason = "NO_DOMAIN_SPECIFIC_KB_MATCH"

        return KnowledgeBaseResolution(
            tenant_id=security_context.tenant_id,
            knowledge_base_ids=selected_kb_ids,
            authorized_document_ids=selected_doc_ids,
            vector_collections=collections,
            candidates=candidates,
            has_indexed_documents=True,
            excluded_unauthorized_count=excluded_unauth,
            excluded_inactive_or_unindexed_count=excluded_inactive,
            confidence=round(top_score, 3),
            fallback_reason=fallback_reason,
        )
