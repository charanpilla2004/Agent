"""In-Process Integration Adapter Bridging Agent 12 Output to Agent 13 Context Assembly & Agent 14."""
from typing import Any, List, Optional
from sqlalchemy.orm import Session

from database.connection import SyncSessionLocal
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import (
    Agent13AssembleRequest,
    ApprovedEvidenceInput,
    QuestionComponentInput,
)
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import Agent13ContextPackage
from agents.agent_13_context_engineering_assembly.app.services.context_assembly_service import ContextAssemblyService


class Agent13Interface:
    """Zero-HTTP orchestrator facade translating Agent 12 outputs cleanly into Agent 13 context packages."""

    _default_service: Optional[ContextAssemblyService] = None

    @classmethod
    def get_service(cls) -> ContextAssemblyService:
        if cls._default_service is None:
            cls._default_service = ContextAssemblyService()
        return cls._default_service

    @classmethod
    def assemble_from_upstream(
        cls,
        *,
        validated_query: Any,
        evaluation_response: Any,
        routing_plan: Optional[Any] = None,
        transformation_plan: Optional[Any] = None,
        db_session: Optional[Session] = None,
        generation_model: str = "gemini-1.5-flash",
        service: Optional[ContextAssemblyService] = None,
    ) -> Agent13ContextPackage:
        own_db = db_session is None
        db = db_session or SyncSessionLocal()
        try:
            tenant_id = str(getattr(validated_query, "tenant_id"))
            req_id = str(getattr(validated_query, "request_id"))
            user_id = getattr(validated_query, "user_id", None)
            trace_id = getattr(validated_query, "trace_id", None)
            resolved_tp_q = (
                getattr(transformation_plan, "resolved_query", None)
                if transformation_plan is not None
                else None
            )
            orig_query = str(
                resolved_tp_q
                or getattr(validated_query, "normalized_query", None)
                or getattr(validated_query, "original_query", "")
            )

            raw_roles = getattr(validated_query, "user_roles", None)
            if not raw_roles:
                sr = getattr(validated_query, "user_role", None)
                raw_roles = [sr] if sr else ["user"]
            user_roles = [str(r) for r in raw_roles if r]

            raw_groups = getattr(validated_query, "group_ids", None)
            if not raw_groups and getattr(validated_query, "metadata", None) is not None:
                raw_groups = (validated_query.metadata.document_access_scope or {}).get("group_ids", [])
            group_ids = [str(g) for g in (raw_groups or []) if g]

            kb_ids: List[str] = []
            if routing_plan is not None and getattr(routing_plan, "execution_plan", None) is not None:
                kb_ids = list(getattr(routing_plan.execution_plan, "knowledge_base_ids", []) or [])

            transformed_qs: List[str] = []
            if transformation_plan is not None:
                transformed_qs = [
                    str(q.query_text)
                    for q in list(getattr(transformation_plan, "queries", []) or [])
                    if getattr(q, "query_text", "")
                ]

            decision_val = str(
                getattr(getattr(evaluation_response, "decision", None), "value", None)
                or getattr(evaluation_response, "decision", "PASS_TO_GENERATION")
            )

            cov_obj = getattr(evaluation_response, "coverage", None)
            q_comps: List[QuestionComponentInput] = []
            if cov_obj is not None:
                for c in list(getattr(cov_obj, "components", []) or []):
                    q_comps.append(
                        QuestionComponentInput(
                            component_id=str(c.component_id),
                            question_text=str(c.question_text),
                            criticality=str(getattr(c, "criticality", "required")),
                            covered=bool(getattr(c, "covered", False)),
                        )
                    )

            approved_items: List[ApprovedEvidenceInput] = []
            for idx, sel in enumerate(list(getattr(evaluation_response, "selected_evidence", []) or [])):
                cmeta = dict(getattr(sel, "citation_metadata", {}) or {})
                smeta = dict(cmeta.get("section_metadata", {}) or {})
                sec_path = smeta.get("section_path") or smeta.get("section_title")
                approved_items.append(
                    ApprovedEvidenceInput(
                        evidence_id=f"A12-{idx + 1}-{sel.chunk_id}",
                        chunk_id=str(sel.chunk_id),
                        parent_chunk_id=getattr(sel, "parent_chunk_id", None),
                        document_id=str(sel.document_id),
                        document_version=cmeta.get("document_version"),
                        tenant_id=str(sel.tenant_id),
                        knowledge_base_id=getattr(sel, "knowledge_base_id", None),
                        source_filename=smeta.get("document_name"),
                        text=str(sel.text),
                        page_start=cmeta.get("page_number"),
                        page_end=cmeta.get("page_number"),
                        section_path=sec_path if isinstance(sec_path, str) else (" > ".join(sec_path) if isinstance(sec_path, list) else None),
                        relevance_score=float(getattr(sel, "relevance_score", 0.7)),
                        authority_label=getattr(sel, "authority_label", None),
                        effective_from=cmeta.get("effective_from"),
                        effective_until=cmeta.get("effective_to"),
                        retrieval_origin=str(getattr(sel, "retrieval_source", "hybrid")),
                        supported_components=list(getattr(sel, "supported_components", []) or []),
                        document_type=cmeta.get("document_type"),
                        content_hash=getattr(sel, "content_hash", None),
                        approved=True,
                        metadata=cmeta,
                    )
                )

            req = Agent13AssembleRequest(
                request_id=req_id,
                tenant_id=tenant_id,
                authenticated_user_id=str(user_id) if user_id else None,
                user_roles=user_roles,
                group_ids=group_ids,
                knowledge_base_ids=kb_ids,
                original_query=orig_query,
                transformed_queries=transformed_qs,
                evidence_status=decision_val,
                approved_evidence=approved_items,
                question_components=q_comps,
                generation_model=generation_model,
                trace_id=str(trace_id) if trace_id else None,
            )

            svc = service or cls.get_service()
            return svc.assemble(
                req,
                verified_tenant_id=tenant_id,
                db_session=db,
            )
        finally:
            if own_db:
                db.close()
