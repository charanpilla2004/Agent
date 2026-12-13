"""Query Preprocessing, Caching, Validation & Dense Vector Generation Service."""
import math
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import DenseQueryItem
from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import EmbeddingModelConfig
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.exceptions import EmbeddingGenerationError
from agents.agent_08_dense_retrieval.app.integrations.embedding_provider import Agent8EmbeddingProvider
from agents.agent_08_dense_retrieval.app.monitoring.metrics import metrics_recorder
from agents.agent_08_dense_retrieval.app.utils.cache import TenantScopedCache
from agents.agent_08_dense_retrieval.app.utils.retry import CircuitBreaker, retry_with_backoff

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")


class QueryEmbeddingService:
    """Safely preprocesses queries and produces validated dense query embeddings."""

    def __init__(
        self,
        *,
        provider: Optional[Agent8EmbeddingProvider] = None,
        cache: Optional[TenantScopedCache] = None,
        circuit_breaker: Optional[CircuitBreaker] = None,
    ):
        self.provider = provider or Agent8EmbeddingProvider()
        self.cache = cache or TenantScopedCache(ttl_seconds=settings.EMBEDDING_CACHE_TTL)
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=settings.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            reset_timeout_seconds=settings.CIRCUIT_BREAKER_RESET_SECONDS,
        )

    @staticmethod
    def preprocess_query(text: str) -> str:
        """Unicode NFC + safe whitespace & control char removal preserving numbers, dates & entities."""
        if not text or not text.strip():
            raise EmbeddingGenerationError("Query text cannot be empty for embedding.", retryable=False)
        cleaned = unicodedata.normalize("NFC", text)
        cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        if not cleaned:
            raise EmbeddingGenerationError("Query text became empty after normalization.", retryable=False)

        # Token-count approximation guardrail (prevent silent truncation of oversized prompts)
        approx_tokens = len(cleaned.split())
        if approx_tokens > settings.EMBEDDING_MAX_TOKENS * 2:
            raise EmbeddingGenerationError(
                f"Query exceeds embedding token limit (~{approx_tokens} words > {settings.EMBEDDING_MAX_TOKENS} tokens); use Agent 7 decomposition.",
                retryable=False,
            )
        return cleaned

    @staticmethod
    def validate_vector(vector: List[float], expected_dim: int) -> List[float]:
        if not vector or len(vector) != expected_dim:
            raise EmbeddingGenerationError(
                f"Invalid query embedding dimension: got {len(vector) if vector else 0}, expected {expected_dim}.",
                retryable=False,
            )
        norm_sq = 0.0
        for v in vector:
            if not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
                raise EmbeddingGenerationError("Query embedding contains NaN or Infinity.", retryable=False)
            norm_sq += float(v) * float(v)
        if norm_sq <= 1e-12:
            raise EmbeddingGenerationError("Query embedding is an invalid zero vector.", retryable=False)
        return [float(v) for v in vector]

    def embed_queries(
        self,
        *,
        tenant_id: str,
        queries: List[DenseQueryItem],
        model_cfg: EmbeddingModelConfig,
    ) -> Tuple[Dict[str, List[float]], int]:
        """Returns ({query_id: embedding_vector}, cache_hits)."""
        vectors: Dict[str, List[float]] = {}
        to_embed: List[Tuple[str, str]] = []
        cache_hits = 0

        for q in queries:
            if q.precomputed_vector is not None:
                vectors[q.query_id] = self.validate_vector(q.precomputed_vector, model_cfg.dimensions)
                continue

            prepared = self.preprocess_query(q.text)
            cache_key = TenantScopedCache.build_embedding_key(
                tenant_id=tenant_id,
                model_id=model_cfg.model_id,
                model_version=model_cfg.model_version,
                query_text=prepared,
            )
            cached = self.cache.get(cache_key)
            if cached is not None:
                vectors[q.query_id] = cached
                cache_hits += 1
                metrics_recorder.record_cache_hit("embedding", 1)
            else:
                to_embed.append((q.query_id, prepared))

        # Batch uncached queries bounded by configured EMBEDDING_BATCH_SIZE
        batch_size = settings.EMBEDDING_BATCH_SIZE
        for i in range(0, len(to_embed), batch_size):
            batch = to_embed[i : i + batch_size]
            texts = [item[1] for item in batch]

            def _call() -> List[List[float]]:
                return self.provider.embed_queries_batch(
                    texts=texts,
                    model_name=model_cfg.model_name,
                    dimensions=model_cfg.dimensions,
                )

            try:
                raw_vecs = retry_with_backoff(
                    _call,
                    max_retries=settings.MAX_RETRIES,
                    backoff_base=settings.RETRY_BACKOFF_BASE,
                    circuit_breaker=self.circuit_breaker,
                    on_retry=lambda *_: metrics_recorder.record_retry("embedding"),
                )
            except EmbeddingGenerationError:
                raise
            except Exception as exc:
                metrics_recorder.record_failure("embedding_error")
                raise EmbeddingGenerationError(f"Query embedding generation failed: {exc}", retryable=True) from exc

            for (qid, prepared_text), vec in zip(batch, raw_vecs):
                valid = self.validate_vector(vec, model_cfg.dimensions)
                vectors[qid] = valid
                ck = TenantScopedCache.build_embedding_key(
                    tenant_id=tenant_id,
                    model_id=model_cfg.model_id,
                    model_version=model_cfg.model_version,
                    query_text=prepared_text,
                )
                self.cache.set(ck, valid)

        return vectors, cache_hits
