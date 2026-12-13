"""Benchmark Runner comparing Agent 10 Fusion Ordering vs Agent 11 Reranked Outputs."""
import time
from typing import Any, Dict, List

from agents.agent_11_cross_encoder_reranking.app.evaluation.dataset_loader import LabeledRerankCase
from agents.agent_11_cross_encoder_reranking.app.evaluation.metrics import evaluate_ranking_bundle, percentile
from agents.agent_11_cross_encoder_reranking.app.infrastructure.resource_monitor import ResourceMonitor
from agents.agent_11_cross_encoder_reranking.app.schemas.input_schema import RerankConfigInput, RerankRequest
from agents.agent_11_cross_encoder_reranking.app.services.reranker_service import RerankerService


class RerankBenchmark:
    """Runs repeatable quality + latency (P50/P95/P99) + throughput + memory benchmarks."""

    @staticmethod
    def run(
        service: RerankerService,
        dataset: List[LabeledRerankCase],
        *,
        config: RerankConfigInput,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        fusion_rows: List[Dict[str, object]] = []
        rerank_rows: List[Dict[str, object]] = []
        latencies_ms: List[float] = []
        errors = 0
        timeouts = 0

        start_wall = time.perf_counter()
        for case in dataset:
            fusion_sorted = sorted(case.candidates, key=lambda c: c.fusion_rank)
            fusion_rows.append(
                {
                    "ranked_ids": [c.chunk_id for c in fusion_sorted],
                    "relevant_ids": case.relevant_chunk_ids,
                }
            )
            req = RerankRequest(
                request_id=f"BENCH-{case.case_id}",
                tenant_id=case.tenant_id,
                original_query=case.original_query,
                candidates=case.candidates,
                config=config.model_copy(update={"use_cache": False}),
            )
            t0 = time.perf_counter()
            resp = service.rerank(req, verified_tenant_id=case.tenant_id)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if resp.errors:
                errors += 1
                if any("timeout" in e.lower() for e in resp.errors):
                    timeouts += 1
            rerank_rows.append(
                {
                    "ranked_ids": [r.chunk_id for r in resp.results],
                    "relevant_ids": case.relevant_chunk_ids,
                }
            )

        wall_sec = max(1e-6, time.perf_counter() - start_wall)
        res_snap = ResourceMonitor.capture()
        return {
            "cases_count": len(dataset),
            "agent10_baseline": evaluate_ranking_bundle(queries_results=fusion_rows, k=top_k),
            "agent11_reranked": evaluate_ranking_bundle(queries_results=rerank_rows, k=top_k),
            "latency_ms": {
                "avg": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
                "p50": percentile(latencies_ms, 50),
                "p95": percentile(latencies_ms, 95),
                "p99": percentile(latencies_ms, 99),
            },
            "throughput_qps": round(len(dataset) / wall_sec, 2),
            "error_rate": round(errors / len(dataset), 4) if dataset else 0.0,
            "timeout_rate": round(timeouts / len(dataset), 4) if dataset else 0.0,
            "memory": res_snap.model_dump(),
        }
