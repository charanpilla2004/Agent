"""Unit & Edge-Case Tests covering RRF/WRRF Math, Score Handling, Deduplication, Subquestions & Config."""
import math
import pytest
from pydantic import ValidationError

from agents.agent_10_hybrid_retrieval_fusion.app.exceptions.fusion_exceptions import (
    FusionConflictError,
    FusionExecutionError,
    FusionValidationError,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_config import (
    AggregationPolicy,
    FusionAlgorithm,
    FusionRuntimeConfig,
    ScoreNormalizationMode,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_request import HybridFusionRequest
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.fusion_response import FusionStatus
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.query_context import (
    QueryVariantInfo,
    RetrieverExecutionEnvelope,
)
from agents.agent_10_hybrid_retrieval_fusion.app.schemas.retrieval_result import (
    RawRetrievalCandidate,
    RetrieverType,
)
from agents.agent_10_hybrid_retrieval_fusion.app.services.fusion_orchestrator import HybridFusionService
from agents.agent_10_hybrid_retrieval_fusion.app.services.score_handler import ScoreHandler


def _cand(
    chunk_id: str,
    retriever: RetrieverType,
    rank: int,
    score: float,
    *,
    qid: str = "Q1",
    doc_id: str = "DOC-1",
    tenant_id: str = "T1",
    doc_ver: int = 1,
    subq: str | None = None,
    qtype: str = "original",
    qweight: float = 1.0,
    is_hyde: bool = False,
    exec_id: str | None = None,
) -> RawRetrievalCandidate:
    return RawRetrievalCandidate(
        chunk_id=chunk_id,
        document_id=doc_id,
        tenant_id=tenant_id,
        knowledge_base_id="KB-1",
        document_version=doc_ver,
        query_id=qid,
        subquestion_id=subq,
        query_type=qtype,
        query_weight=qweight,
        retriever=retriever,
        original_rank=rank,
        original_score=score,
        score_type="cosine_similarity" if retriever == RetrieverType.DENSE else "bm25_raw",
        retrieval_execution_id=exec_id or f"exec_{retriever.value}_{qid}",
        is_hyde=is_hyde,
        text=f"Chunk text for {chunk_id}",
    )


def test_standard_rrf_exact_manual_math_and_tie_breaking():
    svc = HybridFusionService()
    # Chunk A: Dense rank 1, Sparse rank 2 => 1/(60+1) + 1/(60+2) = 1/61 + 1/62
    # Chunk B: Dense rank 2, Sparse absent  => 1/(60+2)
    # Chunk C: Dense absent, Sparse rank 1 => 1/(60+1)
    req = HybridFusionRequest(
        request_id="REQ-RRF-1",
        tenant_id="T1",
        original_query="leave policy",
        dense_results=[
            _cand("CH-A", RetrieverType.DENSE, 1, 0.91),
            _cand("CH-B", RetrieverType.DENSE, 2, -0.15),  # Negative cosine handled cleanly!
        ],
        sparse_results=[
            _cand("CH-C", RetrieverType.SPARSE, 1, 18.4),
            _cand("CH-A", RetrieverType.SPARSE, 2, 14.1),
        ],
        fusion_config=FusionRuntimeConfig(algorithm=FusionAlgorithm.RRF, rrf_k=60, top_n=10),
    )
    resp = svc.fuse(req, verified_tenant_id="T1", use_cache=False)
    assert resp.status == FusionStatus.SUCCESS
    assert [c.chunk_id for c in resp.candidates] == ["CH-A", "CH-C", "CH-B"]

    expected_a = round((1.0 / 61.0) + (1.0 / 62.0), 10)
    expected_c = round(1.0 / 61.0, 10)
    expected_b = round(1.0 / 62.0, 10)
    assert math.isclose(resp.candidates[0].fusion_score, expected_a, rel_tol=1e-9)
    assert math.isclose(resp.candidates[1].fusion_score, expected_c, rel_tol=1e-9)
    assert math.isclose(resp.candidates[2].fusion_score, expected_b, rel_tol=1e-9)

    # Original scores and ranks preserved untouched
    assert resp.candidates[0].original_ranks == {"dense": 1, "sparse": 2}
    assert resp.candidates[0].original_scores == {"dense": 0.91, "sparse": 14.1}


def test_weighted_rrf_and_zero_weight_fallback():
    svc = HybridFusionService()
    req = HybridFusionRequest(
        request_id="REQ-WRRF-1",
        tenant_id="T1",
        original_query="Clause 7.2",
        dense_results=[_cand("CH-D", RetrieverType.DENSE, 1, 0.88)],
        sparse_results=[_cand("CH-S", RetrieverType.SPARSE, 1, 22.5)],
        fusion_config=FusionRuntimeConfig(
            algorithm=FusionAlgorithm.WEIGHTED_RRF,
            rrf_k=60,
            dense_weight=0.3,
            sparse_weight=0.7,
            aggregation_policy=AggregationPolicy.SUM,
        ),
    )
    resp = svc.fuse(req, verified_tenant_id="T1", use_cache=False)
    # CH-S (sparse rank 1, w=0.7) beats CH-D (dense rank 1, w=0.3)
    assert [c.chunk_id for c in resp.candidates] == ["CH-S", "CH-D"]
    assert math.isclose(resp.candidates[0].fusion_score, 0.7 / 61.0, abs_tol=1e-9)

    # Both zero weights -> uniform 0.5 / 0.5 fallback
    zero_req = req.model_copy(
        update={
            "request_id": "REQ-ZERO-W",
            "fusion_config": FusionRuntimeConfig(
                algorithm=FusionAlgorithm.WEIGHTED_RRF, dense_weight=0.0, sparse_weight=0.0
            ),
        }
    )
    z_resp = svc.fuse(zero_req, verified_tenant_id="T1", use_cache=False)
    assert z_resp.fusion_metadata.weights == {"dense": 0.5, "sparse": 0.5}


def test_multi_query_rag_fusion_subquestion_coverage_and_hyde_safety():
    svc = HybridFusionService()
    # Two subquestions: SQ-1 has high scores across Q1+Q2+HyDE; SQ-2 has only sparse Q3 hits with lower total score
    req = HybridFusionRequest(
        request_id="REQ-MQ-SUBQ",
        tenant_id="T1",
        original_query="Compare maternity leave and severance",
        query_variants=[
            QueryVariantInfo(query_id="Q1", subquestion_id="SQ-1", query_text="maternity leave", query_type="original", weight=1.2),
            QueryVariantInfo(query_id="Q2", subquestion_id="SQ-1", query_text="maternity benefits", query_type="hyde", is_hyde=True, weight=0.75),
            QueryVariantInfo(query_id="Q3", subquestion_id="SQ-2", query_text="severance notice", query_type="decomposed", weight=1.0),
        ],
        dense_results=[
            _cand("CH-SQ1-A", RetrieverType.DENSE, 1, 0.9, qid="Q1"),
            _cand("CH-SQ1-B", RetrieverType.DENSE, 2, 0.8, qid="Q1"),
            _cand("CH-SQ1-A", RetrieverType.DENSE, 1, 0.85, qid="Q2"),
            _cand("CH-SQ1-C", RetrieverType.DENSE, 2, 0.75, qid="Q2"),
        ],
        sparse_results=[
            _cand("CH-SQ1-A", RetrieverType.SPARSE, 1, 12.0, qid="Q1"),
            _cand("CH-SQ2-X", RetrieverType.SPARSE, 1, 10.0, qid="Q3"),
            _cand("CH-SQ2-Y", RetrieverType.SPARSE, 2, 8.0, qid="Q3"),
        ],
        fusion_config=FusionRuntimeConfig(
            algorithm=FusionAlgorithm.WEIGHTED_RRF,
            top_n=3,
            min_candidates_per_subquestion=1,
            subquestion_coverage_enabled=True,
        ),
    )
    resp = svc.fuse(req, verified_tenant_id="T1", use_cache=False)
    top_ids = {c.chunk_id for c in resp.candidates}
    # Subquestion quota guarantees CH-SQ2-X stays inside top_n=3 despite SQ-1 multi-query accumulation!
    assert "CH-SQ2-X" in top_ids
    sq1_cand = next(c for c in resp.candidates if c.chunk_id == "CH-SQ1-A")
    assert sq1_cand.hyde_assisted is True
    assert sq1_cand.source_metadata.get("hyde_assisted") is True


def test_version_aware_dedup_conflicting_chunks_and_score_normalization_edge_cases():
    svc = HybridFusionService()
    # Conflicting owner for same chunk_id raises FusionConflictError
    conflict_req = HybridFusionRequest(
        request_id="REQ-CONFLICT",
        tenant_id="T1",
        original_query="test",
        dense_results=[_cand("CH-SAME", RetrieverType.DENSE, 1, 0.8, doc_id="DOC-1")],
        sparse_results=[_cand("CH-SAME", RetrieverType.SPARSE, 1, 9.0, doc_id="DOC-2")],
    )
    with pytest.raises(FusionConflictError):
        svc.fuse(conflict_req, verified_tenant_id="T1", use_cache=False)

    # Same chunk different versions stay separate in version-aware registry
    ver_req = HybridFusionRequest(
        request_id="REQ-VERSIONS",
        tenant_id="T1",
        original_query="test",
        dense_results=[_cand("CH-V", RetrieverType.DENSE, 1, 0.9, doc_id="DOC-1", doc_ver=2)],
        sparse_results=[_cand("CH-V", RetrieverType.SPARSE, 1, 5.0, doc_id="DOC-1", doc_ver=1)],
    )
    v_resp = svc.fuse(ver_req, verified_tenant_id="T1", use_cache=False)
    assert len(v_resp.candidates) == 2

    # Score handler zero-variance & NaN/Inf Pydantic guardrails
    same_scores = [
        _cand("C1", RetrieverType.DENSE, 1, 5.0),
        _cand("C2", RetrieverType.DENSE, 2, 5.0),
    ]
    z = ScoreHandler.compute_experimental_normalized_scores(same_scores, ScoreNormalizationMode.Z_SCORE)
    assert all(val == 0.0 for val in z.values())

    with pytest.raises(ValidationError):
        RawRetrievalCandidate(
            chunk_id="C1", document_id="D1", tenant_id="T1", query_id="Q1",
            retriever=RetrieverType.DENSE, original_rank=1, original_score=float("nan"),
            retrieval_execution_id="E1",
        )
    with pytest.raises(ValidationError):
        FusionRuntimeConfig(rrf_k=0)


def test_failure_scenarios_empty_partial_and_both_failed():
    svc = HybridFusionService()
    # Both empty -> no_results
    empty_resp = svc.fuse(
        HybridFusionRequest(request_id="R-EMP", tenant_id="T1", original_query="x"),
        verified_tenant_id="T1",
        use_cache=False,
    )
    assert empty_resp.status == FusionStatus.NO_RESULTS

    # Dense fails / times out + Sparse succeeds -> partial_success with sparse hits
    partial_resp = svc.fuse(
        HybridFusionRequest(
            request_id="R-PART",
            tenant_id="T1",
            original_query="Clause 7.2",
            sparse_results=[_cand("CH-S1", RetrieverType.SPARSE, 1, 14.0)],
            dense_execution=RetrieverExecutionEnvelope(retriever="dense", execution_id="D1", status="TIMEOUT", timed_out=True),
            sparse_execution=RetrieverExecutionEnvelope(retriever="sparse", execution_id="S1", status="SUCCESS"),
        ),
        verified_tenant_id="T1",
        use_cache=False,
    )
    assert partial_resp.status == FusionStatus.PARTIAL_SUCCESS
    assert len(partial_resp.candidates) == 1

    # Both fail -> raises FusionExecutionError
    both_fail = HybridFusionRequest(
        request_id="R-FAIL",
        tenant_id="T1",
        original_query="Clause 7.2",
        dense_execution=RetrieverExecutionEnvelope(retriever="dense", execution_id="D1", status="FAILED", error_message="down"),
        sparse_execution=RetrieverExecutionEnvelope(retriever="sparse", execution_id="S1", status="FAILED", error_message="down"),
    )
    with pytest.raises(FusionExecutionError):
        svc.fuse(both_fail, verified_tenant_id="T1", use_cache=False)
