"""Adapter Converting Real Agent 13 Agent13ContextPackage into Validated Agent14GenerateRequest."""
from typing import Any, List, Optional

from agents.agent_14_grounded_answer_generation.app.models.request_models import (
    Agent14GenerateRequest,
    ContextConflictInput,
    ContextEvidenceItemInput,
    DecomposedSubQuestionInput,
    GenerationConfigInput,
)


class ContextLoader:
    """Translates Agent 13's structured package without altering upstream contracts."""

    @staticmethod
    def from_agent13_package(
        *,
        package: Any,
        request_id: Optional[str] = None,
        verified_tenant_id: Optional[str] = None,
        verified_user_id: Optional[str] = None,
        authorized_kb_ids: Optional[List[str]] = None,
        generation_config: Optional[GenerationConfigInput] = None,
        conversation_id: Optional[str] = None,
        conversation_history: Optional[List[dict]] = None,
        conversation_memory_context: str = "",
    ) -> Agent14GenerateRequest:
        tenant_id = str(verified_tenant_id or getattr(package, "tenant_id"))
        req_id = str(request_id or getattr(package, "request_id"))
        ctx_id = str(getattr(package, "context_id"))
        orig_q = str(getattr(package, "query", ""))
        pkg_status = str(getattr(getattr(package, "status", None), "value", None) or getattr(package, "status", ""))

        ev_list: List[ContextEvidenceItemInput] = []
        for item in list(getattr(package, "evidence", []) or []):
            first_cit = item.citations[0] if getattr(item, "citations", None) else None
            ev_list.append(
                ContextEvidenceItemInput(
                    evidence_id=getattr(item, "evidence_id", None),
                    chunk_id=str(item.chunk_id),
                    document_id=str(item.document_id),
                    document_name=getattr(first_cit, "source_filename", None) if first_cit else None,
                    source=str(getattr(first_cit, "retrieval_origin", "hybrid") if first_cit else "hybrid"),
                    page=getattr(first_cit, "page_start", None) if first_cit else None,
                    section=getattr(first_cit, "section_path", None) if first_cit else None,
                    text=str(item.text),
                    document_version=getattr(first_cit, "document_version", None) if first_cit else None,
                    tenant_id=str(item.tenant_id),
                    knowledge_base_id=getattr(first_cit, "knowledge_base_id", None) if first_cit else None,
                    priority_class=str(getattr(getattr(item, "priority_class", None), "value", "SUPPORTING")),
                    supported_components=list(getattr(item, "supported_components", []) or []),
                    exception_ids=list(getattr(item, "exception_ids", []) or []),
                    conflict_ids=list(getattr(item, "conflict_ids", []) or []),
                )
            )

        confs: List[ContextConflictInput] = []
        for c in list(getattr(package, "conflicts", []) or []):
            confs.append(
                ContextConflictInput(
                    conflict_id=str(c.conflict_id),
                    topic_key=str(c.topic_key),
                    evidence_ids=list(getattr(c, "evidence_ids", []) or []),
                    document_ids=list(getattr(c, "document_ids", []) or []),
                    conflicting_values=list(getattr(c, "conflicting_values", []) or []),
                    resolution_status=str(getattr(c, "resolution_status", "UNRESOLVED")),
                    explanation=str(getattr(c, "explanation", "")),
                )
            )

        sub_qs: List[DecomposedSubQuestionInput] = []
        qcov = dict(getattr(package, "question_coverage", {}) or {})
        for comp_id, info in qcov.items():
            if isinstance(info, dict):
                assigned = [e.chunk_id for e in ev_list if comp_id in e.supported_components]
                sub_qs.append(
                    DecomposedSubQuestionInput(
                        subquestion_id=str(comp_id),
                        question_text=str(info.get("question_text") or comp_id),
                        criticality=str(info.get("criticality") or "required"),
                        assigned_chunk_ids=assigned,
                    )
                )

        return Agent14GenerateRequest(
            request_id=req_id,
            tenant_id=tenant_id,
            user_id=str(verified_user_id or getattr(package, "user_id", "") or "") or None,
            conversation_id=conversation_id,
            authorized_kb_ids=list(authorized_kb_ids or []),
            original_query=orig_q,
            evidence_status=pkg_status,
            context_package_id=ctx_id,
            evidence=ev_list,
            conflicts=confs,
            sub_questions=sub_qs,
            conversation_history=list(conversation_history or []),
            conversation_memory_context=str(conversation_memory_context or ""),
            generation_config=generation_config or GenerationConfigInput(),
            trace_id=getattr(package, "trace_id", None),
        )
