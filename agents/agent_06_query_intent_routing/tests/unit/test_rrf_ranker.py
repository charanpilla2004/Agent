"""Unit tests for Downstream Reciprocal Rank Fusion (RRF) and Pre-Fusion Security Filtering."""
import pytest
from multi_agent_rag.services.agent_01_document_ingestion.app.core.rrf_ranker import (
    ReciprocalRankFusion,
)


def test_rrf_basic_calculation_and_duplicate_chunk_fusion():
    # Example from specification:
    # Q1: [A, B, C] | Q2: [B, D, A] | Q3: [A, D, E]
    q1 = [
        {"chunk_id": "A", "document_id": "DOC-1", "tenant_id": "TENANT-A", "file_name": "a.pdf", "text": "Chunk A"},
        {"chunk_id": "B", "document_id": "DOC-1", "tenant_id": "TENANT-A", "file_name": "a.pdf", "text": "Chunk B"},
        {"chunk_id": "C", "document_id": "DOC-2", "tenant_id": "TENANT-A", "file_name": "b.pdf", "text": "Chunk C"},
    ]
    q2 = [
        {"chunk_id": "B", "document_id": "DOC-1", "tenant_id": "TENANT-A", "file_name": "a.pdf", "text": "Chunk B"},
        {"chunk_id": "D", "document_id": "DOC-2", "tenant_id": "TENANT-A", "file_name": "b.pdf", "text": "Chunk D"},
        {"chunk_id": "A", "document_id": "DOC-1", "tenant_id": "TENANT-A", "file_name": "a.pdf", "text": "Chunk A"},
    ]
    q3 = [
        {"chunk_id": "A", "document_id": "DOC-1", "tenant_id": "TENANT-A", "file_name": "a.pdf", "text": "Chunk A"},
        {"chunk_id": "D", "document_id": "DOC-2", "tenant_id": "TENANT-A", "file_name": "b.pdf", "text": "Chunk D"},
        {"chunk_id": "E", "document_id": "DOC-3", "tenant_id": "TENANT-A", "file_name": "c.pdf", "text": "Chunk E"},
    ]
    fused = ReciprocalRankFusion.fuse([q1, q2, q3], k=60, top_k=10, allowed_tenant_id="TENANT-A")
    # Deduplicated: 5 unique chunks A, B, C, D, E
    assert [item["chunk_id"] for item in fused] == ["A", "B", "D", "C", "E"]
    # Exact RRF score for A = 1/(60+1) + 1/(60+3) + 1/(60+1)
    expected_a = round(1 / 61 + 1 / 63 + 1 / 61, 6)
    assert fused[0]["rrf_score"] == expected_a
    # Metadata & per-query tracking preserved
    assert fused[0]["file_name"] == "a.pdf"
    assert fused[0]["ranks_per_query"] == {"query_1": 1, "query_2": 3, "query_3": 1}


def test_rrf_stable_tie_breaking_and_configurable_k():
    l1 = [
        {"chunk_id": "Z", "document_id": "DOC-1", "tenant_id": "T1", "relevance_score": 0.9},
        {"chunk_id": "M", "document_id": "DOC-1", "tenant_id": "T1", "relevance_score": 0.5},
    ]
    l2 = [
        {"chunk_id": "M", "document_id": "DOC-1", "tenant_id": "T1", "relevance_score": 0.5},
        {"chunk_id": "Z", "document_id": "DOC-1", "tenant_id": "T1", "relevance_score": 0.9},
    ]
    # Both Z and M have identical RRF score (1/(10+1) + 1/(10+2)) and best rank 1; Z wins tie via higher raw score
    fused = ReciprocalRankFusion.fuse([l1, l2], k=10, top_k=2)
    assert [x["chunk_id"] for x in fused] == ["Z", "M"]
    assert fused[0]["rrf_score"] == round(1 / 11 + 1 / 12, 6)


def test_rrf_handles_empty_and_partial_lists():
    fused = ReciprocalRankFusion.fuse([[], [{"chunk_id": "X", "tenant_id": "T1"}], []], k=60, top_k=5)
    assert len(fused) == 1
    assert fused[0]["chunk_id"] == "X"
    assert ReciprocalRankFusion.fuse([[], []], k=60, top_k=5) == []


def test_rrf_excludes_unauthorized_chunks_before_fusion():
    l1 = [
        {"chunk_id": "SECRET-B", "document_id": "DOC-B1", "tenant_id": "TENANT-B", "text": "Cross-tenant leak"},
        {"chunk_id": "CONF-A", "document_id": "DOC-A-CONF", "tenant_id": "TENANT-A", "text": "Confidential board memo"},
        {"chunk_id": "PUB-A", "document_id": "DOC-A-PUB", "tenant_id": "TENANT-A", "text": "Public leave policy"},
    ]
    fused = ReciprocalRankFusion.fuse(
        [l1],
        k=60,
        top_k=5,
        allowed_tenant_id="TENANT-A",
        allowed_document_ids=["DOC-A-PUB"],
    )
    assert [x["chunk_id"] for x in fused] == ["PUB-A"]
    # Because unauthorized items were dropped BEFORE rank assignment, PUB-A gets rank 1
    assert fused[0]["ranks_per_query"]["query_1"] == 1
