"""Zero-HTTP Integration Facade Connecting Agent 14 & Agent 13 Outputs into Agent 15 Verification."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
from sqlalchemy.orm import Session

from agents.agent_15_claim_verification.app.api.schemas.request import (
    Agent15VerifyRequest,
    CitationRefInput,
    EvidenceChunkInput,
    VerificationConfigInput,
)
from agents.agent_15_claim_verification.app.api.schemas.response import Agent15VerificationReport
from agents.agent_15_claim_verification.app.graph.workflow import Agent15VerificationWorkflow
from agents.agent_15_claim_verification.app.services.verification_service import ClaimVerificationService


class Agent15Interface:
    """In-process adapter converting Agent 14 generation + Agent 13 evidence into Agent 15 verification."""

    _default_service: Optional[ClaimVerificationService] = None
    _default_workflow: Optional[Agent15VerificationWorkflow] = None

    @classmethod
    def get_workflow(cls) -> Agent15VerificationWorkflow:
        if cls._default_service is None:
            cls._default_service = ClaimVerificationService()
        if cls._default_workflow is None:
            cls._default_workflow = Agent15VerificationWorkflow(service=cls._default_service)
        return cls._default_workflow

    @classmethod
    def verify_from_upstream(
        cls,
        *,
        request_id: str,
        tenant_id: str,
        query: str,
        agent14_response: Any,
        agent13_package: Optional[Any] = None,
        fallback_evidence_items: Optional[List[Dict[str, Any]]] = None,
        user_id: Optional[str] = None,
        knowledge_base_id: Optional[str] = None,
        authorized_kb_ids: Optional[List[str]] = None,
        strict_mode: bool = True,
        require_citations: bool = True,
        max_regeneration_attempts: int = 2,
        db_session: Optional[Session] = None,
        regenerator: Optional[Callable[[Agent15VerifyRequest, Agent15VerificationReport], str]] = None,
        workflow: Optional[Agent15VerificationWorkflow] = None,
    ) -> Agent15VerificationReport:
        answer = str(getattr(agent14_response, "answer", "") or "")
        trace_id = getattr(agent14_response, "trace_id", None)

        # Extract citations from Agent 14 response
        citations: List[CitationRefInput] = []
        raw_cits = list(getattr(agent14_response, "citations", []) or [])
        for idx, c in enumerate(raw_cits, start=1):
            chunk_id = str(getattr(c, "chunk_id", None) or (c.get("chunk_id") if isinstance(c, dict) else ""))
            cit_id = str(
                getattr(c, "citation_id", None)
                or (c.get("citation_id") if isinstance(c, dict) else None)
                or chunk_id
                or f"CIT-{idx:03d}"
            )
            doc_id = getattr(c, "document_id", None) if not isinstance(c, dict) else c.get("document_id")
            page_num = (
                (getattr(c, "page", None) if not isinstance(c, dict) else c.get("page"))
                or (getattr(c, "page_number", None) if not isinstance(c, dict) else c.get("page_number"))
            )
            doc_ver = getattr(c, "document_version", None) if not isinstance(c, dict) else c.get("document_version")
            section = (
                (getattr(c, "section", None) if not isinstance(c, dict) else c.get("section"))
                or (getattr(c, "section_path", None) if not isinstance(c, dict) else c.get("section_path"))
            )
            if isinstance(section, list):
                section = " > ".join(str(x) for x in section)
            if chunk_id:
                citations.append(
                    CitationRefInput(
                        citation_id=cit_id,
                        chunk_id=chunk_id,
                        document_id=str(doc_id) if doc_id else None,
                        page_number=int(page_num) if isinstance(page_num, int) else None,
                        section=str(section) if section else None,
                        document_version=int(doc_ver) if isinstance(doc_ver, int) else None,
                    )
                )

        # Extract evidence chunks from Agent 13 package or fallback retrieved elements
        evidence: List[EvidenceChunkInput] = []
        seen_chunk_ids = set()
        if agent13_package is not None:
            pkg_items = list(
                getattr(agent13_package, "evidence", None)
                or getattr(agent13_package, "evidence_items", None)
                or getattr(agent13_package, "selected_evidence", None)
                or getattr(agent13_package, "context_blocks", None)
                or []
            )
            for item in pkg_items:
                cid = str(getattr(item, "chunk_id", None) or (item.get("chunk_id") if isinstance(item, dict) else ""))
                did = str(getattr(item, "document_id", None) or (item.get("document_id") if isinstance(item, dict) else ""))
                txt = str(
                    getattr(item, "text", None)
                    or getattr(item, "assembled_text", None)
                    or getattr(item, "content", None)
                    or (item.get("text") if isinstance(item, dict) else "")
                    or ""
                )
                tid = str(getattr(item, "tenant_id", None) or (item.get("tenant_id") if isinstance(item, dict) else tenant_id))
                first_cit = (item.citations[0] if getattr(item, "citations", None) else None) if not isinstance(item, dict) else None
                if cid and did and txt and cid not in seen_chunk_ids:
                    seen_chunk_ids.add(cid)
                    sec_path = (
                        (getattr(item, "section_path", None) if not isinstance(item, dict) else item.get("section_path"))
                        or (getattr(first_cit, "section_path", None) if first_cit else None)
                    )
                    if isinstance(sec_path, list):
                        sec_path = " > ".join(str(x) for x in sec_path)
                    kb_id = (
                        (getattr(item, "knowledge_base_id", None) if not isinstance(item, dict) else item.get("knowledge_base_id"))
                        or (getattr(first_cit, "knowledge_base_id", None) if first_cit else None)
                    )
                    doc_ver = (
                        (getattr(item, "document_version", None) if not isinstance(item, dict) else item.get("document_version"))
                        or (getattr(first_cit, "document_version", None) if first_cit else None)
                    )
                    pg_no = (
                        (getattr(item, "page_number", None) if not isinstance(item, dict) else item.get("page_number"))
                        or (getattr(first_cit, "page_start", None) if first_cit else None)
                    )
                    src_fname = (
                        (getattr(item, "source_filename", None) if not isinstance(item, dict) else item.get("source_filename") or item.get("document_name"))
                        or (getattr(first_cit, "source_filename", None) if first_cit else None)
                    )
                    item_meta = {"document_name": str(src_fname)} if src_fname else {}
                    evidence.append(
                        EvidenceChunkInput(
                            chunk_id=cid,
                            document_id=did,
                            text=txt,
                            tenant_id=tid,
                            knowledge_base_id=kb_id,
                            document_version=doc_ver,
                            page_number=pg_no,
                            section_path=str(sec_path) if sec_path else None,
                            metadata=item_meta,
                        )
                    )

        for raw in (fallback_evidence_items or []):
            cid = str(raw.get("chunk_id") or raw.get("element_id") or "")
            did = str(raw.get("document_id") or "")
            txt = str(raw.get("text") or "")
            tid = str(raw.get("tenant_id") or tenant_id)
            if cid and did and txt and cid not in seen_chunk_ids:
                seen_chunk_ids.add(cid)
                fb_fname = raw.get("file_name") or raw.get("document_name")
                evidence.append(
                    EvidenceChunkInput(
                        chunk_id=cid,
                        document_id=did,
                        text=txt,
                        tenant_id=tid,
                        knowledge_base_id=raw.get("knowledge_base_id"),
                        document_version=raw.get("document_version"),
                        page_number=raw.get("page_number"),
                        section_path=raw.get("section_path") if isinstance(raw.get("section_path"), str) else None,
                        metadata={"document_name": str(fb_fname)} if fb_fname else {},
                    )
                )

        # Structured claims generated by Agent 14, if present
        raw_claims = list(getattr(agent14_response, "claims", []) or [])
        structured_claims: List[Dict[str, Any]] = []
        for c in raw_claims:
            if isinstance(c, dict):
                structured_claims.append(c)
            elif hasattr(c, "model_dump"):
                d = c.model_dump()
                structured_claims.append(
                    {
                        "claim_id": d.get("claim_id"),
                        "text": d.get("claim_text") or d.get("text") or "",
                        "citations": d.get("cited_chunk_ids") or d.get("citations") or [],
                    }
                )

        req = Agent15VerifyRequest(
            request_id=request_id,
            tenant_id=tenant_id,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            authorized_kb_ids=authorized_kb_ids or ([knowledge_base_id] if knowledge_base_id else []),
            query=query,
            generated_answer=answer,
            citations=citations,
            evidence=evidence,
            structured_claims=structured_claims,
            trace_id=trace_id,
            verification_config=VerificationConfigInput(
                strict_mode=strict_mode,
                require_citations=require_citations,
                max_regeneration_attempts=max_regeneration_attempts,
            ),
        )
        wf = workflow or cls.get_workflow()
        return wf.run(
            request=req,
            verified_tenant_id=tenant_id,
            db_session=db_session,
            regenerator=regenerator,
        )
