"""Dense Search Strategy Resolver matching collection vector & metric configuration."""
from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import DenseRetrievalRequest
from agents.agent_08_dense_retrieval.app.api.schemas.retrieval_schema import (
    CollectionInfo,
    EmbeddingModelConfig,
    SearchStrategyConfig,
)
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.constants import DistanceMetric, SearchMode


class SearchStrategyResolver:
    """Computes search strategy parameters (metric, HNSW ef, exact vs approximate, over-fetch)."""

    @staticmethod
    def resolve(
        *,
        request: DenseRetrievalRequest,
        model_cfg: EmbeddingModelConfig,
        collection_info: CollectionInfo,
    ) -> SearchStrategyConfig:
        prefs = request.retrieval_preferences
        top_k = min(max(1, prefs.top_k), settings.MAX_TOP_K)
        per_query_k = min(
            max(1, prefs.per_query_top_k or top_k),
            settings.MAX_TOP_K,
        )
        overfetch = int(round(per_query_k * settings.CANDIDATE_OVERFETCH_MULTIPLIER))
        overfetch = min(max(per_query_k, overfetch), settings.MAX_TOP_K * 2)

        raw_metric = (collection_info.distance_metric or model_cfg.distance_metric or "Cosine").lower()
        if raw_metric in {"cosine", "cos"}:
            metric = DistanceMetric.COSINE
        elif raw_metric in {"dot", "ip"}:
            metric = DistanceMetric.DOT
        else:
            metric = DistanceMetric.EUCLIDEAN

        exact = prefs.search_mode == SearchMode.EXACT
        return SearchStrategyConfig(
            search_mode=prefs.search_mode,
            distance_metric=metric,
            top_k=top_k,
            per_query_top_k=per_query_k,
            overfetch_top_k=overfetch,
            hnsw_ef=prefs.hnsw_ef,
            exact=exact,
            timeout_seconds=settings.SEARCH_TIMEOUT_SECONDS,
            named_vector=model_cfg.vector_name,
            include_payload=True,
        )
