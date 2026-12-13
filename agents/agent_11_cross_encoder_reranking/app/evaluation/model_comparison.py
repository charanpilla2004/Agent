"""Multi-Model / Batch-Size / Threshold / Top-N Comparison Harness for Agent 11."""
from typing import Any, Dict, List

from agents.agent_11_cross_encoder_reranking.app.evaluation.benchmark import RerankBenchmark
from agents.agent_11_cross_encoder_reranking.app.evaluation.dataset_loader import LabeledRerankCase
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import RerankConfigInput
from agents.agent_11_cross_encoder_reranking.app.services.reranker_service import RerankerService


class ModelComparator:
    """Runs matrix comparisons across models, batch sizes, thresholds & top-N settings."""

    @staticmethod
    def compare(
        service: RerankerService,
        dataset: List[LabeledRerankCase],
        configs: List[RerankConfigInput],
        *,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        reports: List[Dict[str, Any]] = []
        for cfg in configs:
            report = RerankBenchmark.run(service, dataset, config=cfg, top_k=top_k)
            reports.append(
                {
                    "model_id": cfg.model_id,
                    "batch_size": cfg.batch_size,
                    "top_n": cfg.top_n,
                    "threshold": cfg.threshold,
                    "benchmark": report,
                }
            )
        return reports
