"""Unit Tests: Validation, Preprocessing, Real Tokenizer, Real PyTorch Inference, Thresholds, OOM & Diversity."""
from pathlib import Path
from typing import List, Tuple
import pytest
from pydantic import ValidationError
import torch
from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification

from agents.agent_11_cross_encoder_reranking.app.config.reranker_config import RerankerModelSpec, ThresholdPolicy
from agents.agent_11_cross_encoder_reranking.app.exceptions import InferenceExecutionError, RerankValidationError
from agents.agent_11_cross_encoder_reranking.app.infrastructure.circuit_breaker import CircuitState, RerankerCircuitBreaker
from agents.agent_11_cross_encoder_reranking.app.infrastructure.inference_batcher import InferenceBatcher
from agents.agent_11_cross_encoder_reranking.app.infrastructure.model_loader import ModelLoader
from agents.agent_11_cross_encoder_reranking.app.models.base_reranker import BaseReranker
from agents.agent_11_cross_encoder_reranking.app.models.bge_reranker import BGEReranker
from agents.agent_11_cross_encoder_reranking.app.models.model_registry import ModelRegistry
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import (
    RerankCandidateInput,
    RerankConfigInput,
    RerankRequest,
)
from agents.agent_11_cross_encoder_reranking.app.schemas.model_schema import RerankerModelInfo
from agents.agent_11_cross_encoder_reranking.app.schemas.output_schema import AgentStatus, RerankingOutcomeStatus
from agents.agent_11_cross_encoder_reranking.app.services.candidate_preprocessor import CandidatePreprocessor
from agents.agent_11_cross_encoder_reranking.app.services.context_enricher import ContextEnricher
from agents.agent_11_cross_encoder_reranking.app.services.query_pair_builder import TokenLengthManager
from agents.agent_11_cross_encoder_reranking.app.services.reranker_service import RerankerService


def _cand(cid: str, doc_id: str, text: str, rank: int = 1, score: float = 0.5, tenant: str = "T1") -> RerankCandidateInput:
    return RerankCandidateInput(
        chunk_id=cid,
        document_id=doc_id,
        tenant_id=tenant,
        knowledge_base_id="KB-1",
        text=text,
        fusion_rank=rank,
        fusion_score=score,
        dense_rank=rank,
        sparse_rank=rank,
        dense_score=0.8,
        sparse_score=10.0,
        retrieval_sources=["dense", "sparse"],
        metadata={"document_name": f"{doc_id}.pdf", "page_number": rank, "section_path": ["HR", "Leave"]},
    )


def _create_tiny_local_pytorch_reranker(tmp_dir: Path) -> Tuple[Path, RerankerModelSpec]:
    """Saves a real tiny PyTorch sequence-classification Cross-Encoder + cached HF tokenizer locally."""
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
    cfg = BertConfig(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=1,
    )
    model = BertForSequenceClassification(cfg)
    save_dir = tmp_dir / "tiny_ce"
    save_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(save_dir)
    model.save_pretrained(save_dir)

    spec = RerankerModelSpec(
        model_id="reranker-bge-v2-m3",
        model_name="BAAI/bge-reranker-v2-m3",
        model_revision="local-test-rev",
        tokenizer_revision="local-test-rev",
        artifact_digest="sha256:local-tiny",
        max_seq_length=128,
        default_threshold=-5.0,
    )
    return save_dir, spec


def test_validation_empty_query_nan_and_dedup_different_docs():
    with pytest.raises(ValidationError):
        RerankRequest(request_id="R1", tenant_id="T1", original_query="   ")
    with pytest.raises(ValidationError):
        RerankCandidateInput(
            chunk_id="C1", document_id="D1", tenant_id="T1", text="hi", fusion_score=float("nan")
        )

    # Identical text across DIFFERENT documents must NOT be deduplicated; identical chunk_id IS merged
    c1 = _cand("CH-1", "DOC-1", "| Col1 | Col2 |\n| leave | 22 days |", rank=2, score=0.4)
    c1_dup = _cand("CH-1", "DOC-1", "| Col1 | Col2 |\n| leave | 22 days |", rank=1, score=0.7)
    c2_same_txt = _cand("CH-2", "DOC-2", "| Col1 | Col2 |\n| leave | 22 days |", rank=3, score=0.3)

    prepped = CandidatePreprocessor.deduplicate_and_prepare([c1, c1_dup, c2_same_txt])
    assert [p.candidate.chunk_id for p in prepped] == ["CH-1", "CH-2"]
    assert prepped[0].candidate.fusion_rank == 1
    assert "|" in prepped[0].prepared_text  # table structure preserved

    # Context enrichment avoids duplicating document title/section when already present
    enriched = ContextEnricher.enrich(prepped, enabled=True)
    assert "Section: HR > Leave" in enriched[0].enriched_text


def test_token_length_manager_real_hf_tokenizer_truncation():
    tm = TokenLengthManager(max_seq_length=40)
    long_doc = "First policy sentence explains maternity leave rules clearly. " + ("Extra filler details " * 40)
    q_out, d_out, q_toks, d_toks, was_trunc = tm.enforce_pair_budget(query="maternity leave rules", doc_text=long_doc)
    assert was_trunc is True
    assert q_toks + d_toks <= 40
    assert "maternity leave" in q_out


def test_real_pytorch_cross_encoder_inference_ranking_diversity_and_disabled_mode(tmp_path: Path):
    model_dir, spec = _create_tiny_local_pytorch_reranker(tmp_path)
    runner = BGEReranker(spec, device="cpu", local_files_only=True, model_path_override=str(model_dir))
    runner.load_model()
    assert runner.health_check() is True

    reg = ModelRegistry()
    reg.register_spec(spec)
    loader = ModelLoader()
    loader.register_instance(spec, runner)

    svc = RerankerService(registry=reg, model_loader=loader)

    # Test single & batch inference end-to-end
    cands = [
        _cand("CH-1", "DOC-1", "Permanent employees receive 22 annual leave days.", rank=1, score=0.9),
        _cand("CH-2", "DOC-1", "Second detail inside DOC-1 about carry forward.", rank=2, score=0.8),
        _cand("CH-3", "DOC-2", "Contractors have distinct leave accrual schedule.", rank=3, score=0.7),
    ]
    req = RerankRequest(
        request_id="REQ-PYTORCH-1",
        tenant_id="T1",
        original_query="annual leave days",
        candidates=cands,
        config=RerankConfigInput(top_n=2, batch_size=2, diversity_enabled=True, diversity_max_per_doc=1),
    )
    resp = svc.rerank(req, verified_tenant_id="T1")
    assert resp.status == AgentStatus.SUCCESS
    assert resp.reranking_status == RerankingOutcomeStatus.COMPLETED
    assert len(resp.results) == 2
    assert resp.results[0].reranking.score_computed is True
    assert resp.results[0].reranking.raw_score is not None
    assert resp.results[0].original_scores.fusion_rank >= 1
    # Diversity max_per_doc=1 guarantees DOC-1 and DOC-2 rather than two DOC-1 chunks
    assert len({r.document_id for r in resp.results}) == 2

    # Disabled mode returns SKIPPED in fusion order
    disabled_resp = svc.rerank(
        req.model_copy(update={"request_id": "REQ-DIS", "config": RerankConfigInput(enabled=False, top_n=2)}),
        verified_tenant_id="T1",
    )
    assert disabled_resp.status == AgentStatus.SKIPPED
    assert [r.chunk_id for r in disabled_resp.results] == ["CH-1", "CH-2"]

    # Empty candidates returns EMPTY
    empty_resp = svc.rerank(
        RerankRequest(request_id="REQ-EMP", tenant_id="T1", original_query="leave", candidates=[]),
        verified_tenant_id="T1",
    )
    assert empty_resp.status == AgentStatus.EMPTY


def test_oom_adaptive_batch_halving_threshold_policies_and_circuit_breaker():
    class FlakyOOMReranker(BaseReranker):
        def __init__(self):
            self.seen_sizes: List[int] = []

        def load_model(self) -> None:
            pass

        def predict(self, query: str, document: str) -> float:
            return 1.5

        def predict_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
            self.seen_sizes.append(len(pairs))
            if len(pairs) > 2:
                raise InferenceExecutionError("CUDA out of memory", retryable=True)
            return [0.1 * i - 3.0 for i in range(len(pairs))]  # negative logits below default threshold

        def get_model_info(self) -> RerankerModelInfo:
            return RerankerModelInfo(
                model_id="reranker-bge-v2-m3", model_name="test", model_revision="r1",
                tokenizer_revision="r1", max_seq_length=128, precision="fp32", loaded=True,
            )

        def health_check(self) -> bool:
            return True

        def unload_model(self) -> None:
            pass

    reg = ModelRegistry()
    spec = reg.get_spec("reranker-bge-v2-m3")
    loader = ModelLoader()
    flaky = FlakyOOMReranker()
    loader.register_instance(spec, flaky)

    cb = RerankerCircuitBreaker(failure_threshold=2, recovery_timeout_seconds=0.2)
    svc = RerankerService(registry=reg, model_loader=loader, batcher=InferenceBatcher(2), circuit_breaker=cb)

    cands = [_cand(f"CH-{i}", f"DOC-{i}", f"Chunk {i}", rank=i) for i in range(1, 5)]

    # Test OOM recovery (batch 4 -> halves to 2!) + STRICT_FILTER all below threshold (-1.0)
    resp = svc.rerank(
        RerankRequest(
            request_id="REQ-OOM",
            tenant_id="T1",
            original_query="test",
            candidates=cands,
            config=RerankConfigInput(batch_size=4, threshold=5.0, threshold_policy=ThresholdPolicy.STRICT_FILTER, use_cache=False),
        ),
        verified_tenant_id="T1",
    )
    assert 4 in flaky.seen_sizes and 2 in flaky.seen_sizes
    assert resp.reranking_status == RerankingOutcomeStatus.ALL_BELOW_THRESHOLD
    assert resp.results == []

    # Circuit breaker state transitions cleanly
    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    cb.reset()
    assert cb.state == CircuitState.CLOSED
