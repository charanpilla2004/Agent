"""Integration Tests: Parent-Child DB Expansion, Neighbor Chunks, RAPTOR, LangGraph & Agent 12 Handoff."""
from datetime import datetime, timezone
from types import SimpleNamespace

from database.models import ChunkModel, DocumentModel
from agents.agent_13_context_engineering_assembly.app.repositories.context_repository import ContextRepository
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import (
    Agent13AssembleRequest,
    ApprovedEvidenceInput,
    RaptorSummaryInput,
)
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import ContextPackageStatus
from agents.agent_13_context_engineering_assembly.app.services.context_assembly_service import ContextAssemblyService
from agents.agent_13_context_engineering_assembly.interface import Agent13Interface


def test_parent_expansion_and_neighbor_retrieval_from_chunk_model(isolated_db_session):
    now = datetime.now(timezone.utc)
    isolated_db_session.add(
        DocumentModel(
            id="DOC-HR-PARENT",
            tenant_id="TENANT-INT",
            version=2,
            file_name="leave_policy_v2.pdf",
            file_hash="h_parent",
            mime_type="application/pdf",
            file_size_bytes=1200,
            status="completed",
            raw_storage_path="raw/leave.pdf",
            created_at=now,
            updated_at=now,
        )
    )
    isolated_db_session.add_all([
        ChunkModel(
            id="PARENT-1",
            document_id="DOC-HR-PARENT",
            tenant_id="TENANT-INT",
            parent_chunk_id=None,
            chunk_type="parent",
            chunk_index=0,
            content="Leave Policy Section 4: Employees receive 24 days annual leave. Except during probation, unused days carry forward up to 10 days.",
            token_count=22,
            char_count=135,
            page_number=4,
            section_path="HR > Leave",
            content_hash="hp1",
            custom_metadata={"document_version": 2},
        ),
        ChunkModel(
            id="CHILD-1",
            document_id="DOC-HR-PARENT",
            tenant_id="TENANT-INT",
            parent_chunk_id="PARENT-1",
            chunk_type="child",
            chunk_index=1,
            content="Employees receive 24 days annual leave",  # short / incomplete triggers parent expansion
            token_count=7,
            char_count=38,
            page_number=4,
            section_path="HR > Leave",
            content_hash="hc1",
            custom_metadata={"document_version": 2},
        ),
        ChunkModel(
            id="CHILD-2",
            document_id="DOC-HR-PARENT",
            tenant_id="TENANT-INT",
            parent_chunk_id="PARENT-1",
            chunk_type="child",
            chunk_index=2,
            content="Except during probation, leave requests require manager sign-off.",
            token_count=9,
            char_count=65,
            page_number=4,
            section_path="HR > Leave",
            content_hash="hc2",
            custom_metadata={"document_version": 2},
        ),
    ])
    isolated_db_session.commit()

    svc = ContextAssemblyService(persist_to_db=True)
    req = Agent13AssembleRequest(
        request_id="REQ-INT-EXP",
        tenant_id="TENANT-INT",
        original_query="What is the annual leave carry forward policy and exception?",
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="CHILD-1",
                parent_chunk_id="PARENT-1",
                document_id="DOC-HR-PARENT",
                document_version=2,
                tenant_id="TENANT-INT",
                source_filename="leave_policy_v2.pdf",
                page_start=4,
                section_path="HR > Leave",
                chunk_index=1,
                text="Employees receive 24 days annual leave",
                relevance_score=0.91,
            )
        ],
    )
    pkg = svc.assemble(req, verified_tenant_id="TENANT-INT", db_session=isolated_db_session)
    assert pkg.status in (ContextPackageStatus.READY_FOR_GENERATION, ContextPackageStatus.READY_WITH_WARNINGS)
    assert pkg.context_statistics.parent_expansions_count == 1
    assert "carry forward" in pkg.evidence[0].text

    # When parent expansion is skipped/not triggered, conditional neighbor retrieval fetches adjacent chunk CHILD-2
    req_nb = Agent13AssembleRequest(
        request_id="REQ-INT-NEIGHBOR",
        tenant_id="TENANT-INT",
        allow_parent_expansion=False,
        allow_neighbor_retrieval=True,
        original_query="What is the annual leave carry forward policy and exception?",
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="CHILD-1",
                parent_chunk_id="PARENT-1",
                document_id="DOC-HR-PARENT",
                document_version=2,
                tenant_id="TENANT-INT",
                source_filename="leave_policy_v2.pdf",
                page_start=4,
                section_path="HR > Leave",
                chunk_index=1,
                text="Employees receive 24 days annual leave",
                relevance_score=0.91,
            )
        ],
    )
    pkg_nb = svc.assemble(req_nb, verified_tenant_id="TENANT-INT", db_session=isolated_db_session)
    assert pkg_nb.context_statistics.neighbor_expansions_count >= 1
    assert "probation" in pkg_nb.evidence[0].text.lower()
    # Verify idempotent DB persistence
    rec = ContextRepository.get_by_context_id(
        tenant_id="TENANT-INT",
        context_id=pkg.context_id,
        db_session=isolated_db_session,
    )
    assert rec is not None
    assert rec.request_id == "REQ-INT-EXP"


def test_raptor_summary_conflict_detection_and_agent12_interface(isolated_db_session):
    eval_resp = SimpleNamespace(
        request_id="REQ-A12-TO-A13",
        tenant_id="TENANT-R",
        user_id="U-1",
        trace_id="trace-r-1",
        decision=SimpleNamespace(value="PASS_TO_GENERATION"),
        coverage=SimpleNamespace(components=[SimpleNamespace(component_id="Q1", question_text="Annual leave", criticality="required", covered=True)]),
        selected_evidence=[
            SimpleNamespace(
                chunk_id="CK-1",
                parent_chunk_id=None,
                document_id="DOC-R1",
                tenant_id="TENANT-R",
                knowledge_base_id="KB-HR",
                text="Employees receive 20 days of annual leave.",
                content_hash="hr1",
                relevance_score=0.90,
                authority_label="HIGH_OFFICIAL",
                supported_components=["Q1"],
                retrieval_source="hybrid",
                citation_metadata={
                    "document_version": 1,
                    "page_number": 2,
                    "section_metadata": {"document_name": "hr_policy.pdf", "section_path": "HR"},
                },
            )
        ],
    )
    vq = SimpleNamespace(
        request_id="REQ-A12-TO-A13",
        tenant_id="TENANT-R",
        user_id="U-1",
        trace_id="trace-r-1",
        normalized_query="What is the annual leave policy?",
        user_roles=["employee"],
    )
    svc = ContextAssemblyService(persist_to_db=True)
    pkg = Agent13Interface.assemble_from_upstream(
        validated_query=vq,
        evaluation_response=eval_resp,
        db_session=isolated_db_session,
        service=svc,
    )
    assert pkg.status == ContextPackageStatus.READY_FOR_GENERATION
    assert "20 days" in pkg.formatted_context_text

    # Test inconsistent RAPTOR summary detection directly
    req_raptor = Agent13AssembleRequest(
        request_id="REQ-RAPTOR-CONF",
        tenant_id="TENANT-R",
        original_query="What is the annual leave policy?",
        approved_evidence=[
            ApprovedEvidenceInput(
                chunk_id="CK-1",
                document_id="DOC-R1",
                document_version=1,
                tenant_id="TENANT-R",
                knowledge_base_id="KB-HR",
                source_filename="hr_policy.pdf",
                page_start=2,
                section_path="HR",
                text="Employees receive 20 days of annual leave.",
                relevance_score=0.90,
            )
        ],
        raptor_summaries=[
            RaptorSummaryInput(
                summary_id="SUM-R1",
                tenant_id="TENANT-R",
                knowledge_base_id="KB-HR",
                document_id="DOC-R1",
                document_version=1,
                level="section",
                summary_text="Employees receive 35 days of annual leave.",
                leaf_chunk_ids=["CK-1"],
            )
        ],
    )
    pkg_rap = ContextAssemblyService(persist_to_db=False).assemble(req_raptor, verified_tenant_id="TENANT-R")
    assert pkg_rap.raptor_summaries[0].has_conflict_with_leaf is True
    assert any("leaf" in w.lower() for w in pkg_rap.warnings)
