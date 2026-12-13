"""Unit tests covering validation, execution planning, embedding preprocessing, filters, selection & parent-child logic."""
import math
import pytest
from pydantic import ValidationError

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import (
    DenseQueryItem,
    DenseRetrievalRequest,
    RetrievalPreferencesSchema,
    TrustedAuthorizationContext,
)
from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import (
    RetrievalCandidateMetadata,
    RetrievedCandidate,
    SourceMetadataSchema,
)
from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import EmbeddingModelConfig
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode, RetrievalStatus
from agents.agent_08_dense_retrieval.app.core.exceptions import (
    DenseAccessDeniedError,
    DenseConfigurationError,
    DenseValidationError,
    EmbeddingGenerationError,
)
from agents.agent_08_dense_retrieval.app.integrations.vector_store_client import compile_filter_to_chroma
from agents.agent_08_dense_retrieval.app.services.candidate_selector import CandidateSelector
from agents.agent_08_dense_retrieval.app.services.embedding_config_resolver import EmbeddingConfigResolver
from agents.agent_08_dense_retrieval.app.services.execution_plan_resolver import ExecutionPlanResolver
from agents.agent_08_dense_retrieval.app.services.filter_builder import DynamicFilterBuilder
from agents.agent_08_dense_retrieval.app.services.query_embedding_service import QueryEmbeddingService
from agents.agent_08_dense_retrieval.app.services.request_validator import RequestValidator
from agents.agent_08_dense_retrieval.app.services.result_validator import ResultValidator
from agents.agent_08_dense_retrieval.app.services.score_processor import ScoreProcessor


def _make_cand(chunk_id: str, doc_id: str, score: float, qid: str, rank: int) -> RetrievedCandidate:
    return RetrievedCandidate(
        chunk_id=chunk_id,
        query_ids=[qid],
        originating_query_ids=["Q-ORIG"],
        text=f"Content for {chunk_id}",
        similarity_score=score,
        distance_score=1.0 - score,
        source=SourceMetadataSchema(document_id=doc_id, page_number=1),
        retrieval_metadata=RetrievalCandidateMetadata(
            embedding_model="BAAI/bge-small-en-v1.5",
            embedding_model_id="bge-small",
            embedding_model_version="1.5",
            collection="rag_chunks_bge_small_v1",
            rank_per_query={qid: rank},
            raw_scores_per_query={qid: score},
        ),
    )


def test_request_schema_validation_rejects_duplicate_query_ids_and_empty_text():
    with pytest.raises(ValidationError):
        DenseRetrievalRequest(
            request_id="REQ-1",
            tenant_id="TENANT-A",
            user_id="U1",
            queries=[DenseQueryItem(query_id="Q1", text="   ")],
        )

    with pytest.raises(ValidationError):
        DenseRetrievalRequest(
            request_id="REQ-1",
            tenant_id="TENANT-A",
            user_id="U1",
            queries=[
                DenseQueryItem(query_id="Q1", text="leave policy"),
                DenseQueryItem(query_id="Q1", text="sick leave"),
            ],
        )


def test_request_validator_boundaries_and_mode():
    req = DenseRetrievalRequest(
        request_id="REQ-1",
        tenant_id="TENANT-A",
        user_id="U1",
        queries=[DenseQueryItem(query_id="Q1", text="leave policy")],
        retrieval_preferences=RetrievalPreferencesSchema(mode="InvalidMode"),
    )
    with pytest.raises(DenseValidationError):
        RequestValidator.validate(req)


def test_execution_plan_resolver_respects_flags_and_deduplicates():
    req = DenseRetrievalRequest(
        request_id="REQ-2",
        tenant_id="TENANT-A",
        user_id="U1",
        decomposition_required=False,
        rag_fusion_required=True,
        queries=[
            DenseQueryItem(query_id="Q1", text="What is leave policy?", type="original", priority=1),
            DenseQueryItem(query_id="Q2", text="Subquestion 1", type="decomposed", priority=2),
            DenseQueryItem(query_id="Q3", text="Annual leave entitlement", type="rag_fusion", priority=3),
            DenseQueryItem(query_id="Q4", text="  annual   leave entitlement ", type="rag_fusion", priority=4),
        ],
    )
    selected = ExecutionPlanResolver.resolve_queries(req)
    qids = [q.query_id for q in selected]
    # Subquestion excluded when decomposition_required=False; Q4 deduped with Q3
    assert qids == ["Q1", "Q3"]


def test_query_preprocessing_preserves_dates_numbers_and_rejects_invalid_vectors():
    cleaned = QueryEmbeddingService.preprocess_query("Compare \x002024   vs 2025  leave policy?!")
    assert cleaned == "Compare 2024 vs 2025 leave policy?!"

    with pytest.raises(EmbeddingGenerationError):
        QueryEmbeddingService.validate_vector([0.0] * 384, 384)
    with pytest.raises(EmbeddingGenerationError):
        QueryEmbeddingService.validate_vector([math.nan] + [0.1] * 383, 384)
    with pytest.raises(EmbeddingGenerationError):
        QueryEmbeddingService.validate_vector([0.1] * 100, 384)


def test_embedding_config_resolver_rejects_unknown_or_inactive_model(isolated_env):
    db = isolated_env["db"]
    resolver = EmbeddingConfigResolver(
        registry_override={
            "legacy-inactive": {
                "model_id": "legacy-inactive",
                "model_name": "legacy/v0",
                "model_version": "0",
                "dimensions": 384,
                "distance_metric": "Cosine",
                "provider": "huggingface_local",
                "query_instruction": "",
                "collection_name": "rag_chunks_bge_small_v1",
                "status": "INACTIVE",
            }
        }
    )
    with pytest.raises(DenseConfigurationError):
        resolver.resolve(db, tenant_id="TENANT-A", requested_model_id="missing-model")
    with pytest.raises(DenseConfigurationError):
        resolver.resolve(db, tenant_id="TENANT-A", requested_model_id="legacy-inactive")


def test_dynamic_filter_builder_ast_and_allowlist():
    scope = TrustedAuthorizationContext(
        tenant_id="TENANT-A",
        user_id="U1",
        authorized_knowledge_base_ids=("KB-HR-001",),
        authorized_document_ids=("DOC-A1",),
        explicit_deny_document_ids=("DOC-DENY",),
    )
    req = DenseRetrievalRequest(
        request_id="REQ-F1",
        tenant_id="TENANT-A",
        user_id="U1",
        queries=[DenseQueryItem(query_id="Q1", text="leave")],
        metadata_filters={"domain": "HR", "page_number": {"gte": 1, "lte": 5}},
    )
    fspec = DynamicFilterBuilder.build(scope=scope, request=req, has_registry_docs=True)
    chroma_where = compile_filter_to_chroma(fspec)
    assert chroma_where is not None and "$and" in chroma_where

    bad_req = req.model_copy(update={"metadata_filters": {"unlisted_col": "hack"}})
    with pytest.raises(DenseValidationError):
        DynamicFilterBuilder.build(scope=scope, request=bad_req, has_registry_docs=True)


def test_candidate_selector_deduplicates_merges_provenance_without_rrf():
    c1 = _make_cand("CH-1", "DOC-1", 0.85, "Q1", 1)
    c2 = _make_cand("CH-1", "DOC-1", 0.91, "Q2", 2)
    c3 = _make_cand("CH-2", "DOC-1", 0.72, "Q1", 2)
    selected = CandidateSelector.select([c1, c2, c3], top_k=5, max_per_document=2)
    assert [c.chunk_id for c in selected] == ["CH-1", "CH-2"]
    assert selected[0].similarity_score == 0.91
    assert selected[0].query_ids == ["Q1", "Q2"]
    assert selected[0].retrieval_metadata.rank_per_query == {"Q1": 1, "Q2": 2}

    diag = ScoreProcessor.analyze(selected)
    assert diag["max_score"] == 0.91 and diag["min_score"] == 0.72
    assert ResultValidator.resolve_status(
        candidates=[], queries_succeeded=1, queries_failed=0, is_low_confidence=False
    ) == RetrievalStatus.NO_RESULTS
