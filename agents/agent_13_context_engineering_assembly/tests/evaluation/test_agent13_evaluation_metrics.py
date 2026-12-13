"""Evaluation & Ablation Benchmark Suite for Agent 13 (Compression, MMR, Ordering & Safety Retention)."""
from agents.agent_13_context_engineering_assembly.app.schemas.input_schema import (
    Agent13AssembleRequest,
    ApprovedEvidenceInput,
)
from agents.agent_13_context_engineering_assembly.app.schemas.output_schema import ContextPackageStatus
from agents.agent_13_context_engineering_assembly.app.services.context_assembly_service import ContextAssemblyService
from agents.agent_13_context_engineering_assembly.app.services.token_budgeter import TokenizerAdapter


def _benchmark_items():
    return [
        ApprovedEvidenceInput(
            chunk_id="B1",
            document_id="D1",
            document_version=1,
            tenant_id="T-BENCH",
            source_filename="policy_2025.pdf",
            page_start=2,
            section_path="Leave",
            text="Full-time employees are entitled to 20 days annual leave per year. Employees accrue 1.66 days monthly.",
            relevance_score=0.92,
            authority_label="HIGH_OFFICIAL",
        ),
        ApprovedEvidenceInput(
            chunk_id="B2",
            document_id="D2",
            document_version=1,
            tenant_id="T-BENCH",
            source_filename="policy_2025.pdf",
            page_start=3,
            section_path="Leave > Exceptions",
            text="Except for emergency leave, requests require 14 days advance approval subject to manager discretion.",
            relevance_score=0.58,
            authority_label="HIGH_OFFICIAL",
        ),
        ApprovedEvidenceInput(
            chunk_id="B3",
            document_id="D3",
            document_version=1,
            tenant_id="T-BENCH",
            source_filename="legacy_memo.pdf",
            page_start=1,
            section_path="Leave",
            text="Full-time employees are entitled to 15 days annual leave per year under standard rules.",
            relevance_score=0.79,
            authority_label="LOW_INFORMAL",
        ),
    ]


def test_ablation_compression_mmr_and_ordering_retention():
    TokenizerAdapter("gemini-1.5-flash")  # warm up tokenizer cache once before timing benchmark
    svc = ContextAssemblyService(persist_to_db=False)
    items = _benchmark_items()

    pkg_full = svc.assemble(
        Agent13AssembleRequest(
            request_id="BENCH-FULL",
            tenant_id="T-BENCH",
            original_query="What is the annual leave entitlement and exception?",
            approved_evidence=items,
            enable_mmr=True,
            enable_compression=True,
            ordering_strategy="lost_in_the_middle",
        ),
        verified_tenant_id="T-BENCH",
    )
    pkg_no_mmr = svc.assemble(
        Agent13AssembleRequest(
            request_id="BENCH-NO-MMR",
            tenant_id="T-BENCH",
            original_query="What is the annual leave entitlement and exception?",
            approved_evidence=items,
            enable_mmr=False,
            enable_compression=False,
            ordering_strategy="relevance_desc",
        ),
        verified_tenant_id="T-BENCH",
    )

    for pkg in (pkg_full, pkg_no_mmr):
        assert pkg.status in (ContextPackageStatus.READY_FOR_GENERATION, ContextPackageStatus.READY_WITH_WARNINGS)
        # 100% exception & conflict retention invariant
        assert pkg.validation.exception_preservation_validated is True
        assert pkg.validation.conflict_preservation_validated is True
        assert len(pkg.exception_relationships) >= 1
        assert len(pkg.conflicts) >= 1
        assert all(len(ev.citations) >= 1 for ev in pkg.evidence)
        assert pkg.context_statistics.latency_ms < 2000.0
