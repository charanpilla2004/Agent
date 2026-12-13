"""Privacy-preserving Audit Service, Prometheus Metrics, and OTel Helpers for Agent 06."""
import hashlib
import logging
from typing import Optional
from prometheus_client import Counter, Histogram
from sqlalchemy.orm import Session

from agents.agent_06_query_intent_routing.app.schemas.response import Agent6Response
from database.models import Agent6AuditLogModel

logger = logging.getLogger("agent_06_query_intent_routing")

AGENT6_REQUESTS_TOTAL = Counter(
    "agent06_routing_requests_total",
    "Total routing requests processed by Agent 06",
    ["intent", "query_type", "decision_status"],
)
AGENT6_LATENCY_SECONDS = Histogram(
    "agent06_stage_latency_seconds",
    "Latency of Agent 06 classification, decomposition, RAG-Fusion, registry, and routing stages",
    ["stage"],
)
AGENT6_QUERY_COUNT = Histogram(
    "agent06_generated_query_count",
    "Number of sub-queries and RAG-Fusion queries planned per request",
    ["kind"],
    buckets=(0, 1, 2, 3, 4, 5, 8, 10),
)
AGENT6_LOW_CONFIDENCE_TOTAL = Counter(
    "agent06_low_confidence_total",
    "Total requests with LOW overall routing confidence",
)
AGENT6_FALLBACK_TOTAL = Counter(
    "agent06_fallback_total",
    "Total requests routed via fallback handling",
    ["reason"],
)


def _hash_user(tenant_id: str, user_id: str) -> str:
    return hashlib.sha256(f"{tenant_id}:{user_id}".encode("utf-8")).hexdigest()[:24]


class AuditService:
    """Records privacy-preserving telemetry & durable audit records without raw query text."""

    def __init__(self, db_session: Optional[Session] = None):
        self.db_session = db_session

    def record(self, response: Agent6Response) -> None:
        intent = response.classification.intent
        qtype = response.classification.query_type
        dstatus = response.decision_status.value

        AGENT6_REQUESTS_TOTAL.labels(
            intent=intent,
            query_type=qtype,
            decision_status=dstatus,
        ).inc()
        AGENT6_LATENCY_SECONDS.labels(stage="total").observe(response.processing_duration_ms / 1000.0)
        AGENT6_QUERY_COUNT.labels(kind="subqueries").observe(len(response.query_processing.sub_queries))
        AGENT6_QUERY_COUNT.labels(kind="rag_fusion").observe(len(response.query_processing.generated_search_queries))

        if response.confidence.band.value == "LOW":
            AGENT6_LOW_CONFIDENCE_TOTAL.inc()
        if response.fallback_reason:
            AGENT6_FALLBACK_TOTAL.labels(reason=response.fallback_reason).inc()

        user_hash = _hash_user(response.tenant_id, response.user_id)
        logger.info(
            "Agent06 plan request_id=%s tenant_id=%s user_hash=%s conv_id=%s intent=%s query_type=%s "
            "domain=%s complexity=%s decomp=%s subqueries=%d fusion=%s gen_queries=%d strategy=%s "
            "kbs=%s tools=%s conf=%.3f status=%s fallback=%s duration_ms=%.2f",
            response.request_id,
            response.tenant_id,
            user_hash,
            response.conversation_id,
            intent,
            qtype,
            response.classification.domain,
            response.complexity.level.value,
            response.query_processing.decomposition_required,
            len(response.query_processing.sub_queries),
            response.query_processing.rag_fusion_required,
            len(response.query_processing.generated_search_queries),
            response.query_processing.retrieval_strategy.value,
            response.execution_plan.knowledge_base_ids,
            response.execution_plan.tool_ids,
            response.confidence.overall,
            dstatus,
            response.fallback_reason or "NONE",
            response.processing_duration_ms,
        )

        if self.db_session is None:
            return

        try:
            row = Agent6AuditLogModel(
                request_id=response.request_id,
                trace_id=response.trace_id,
                tenant_id=response.tenant_id,
                user_identifier_hash=user_hash,
                conversation_id=response.conversation_id,
                intent=intent,
                query_type=qtype,
                domain=response.classification.domain,
                subdomain=response.classification.subdomain,
                complexity_level=response.complexity.level.value,
                complexity_score=response.complexity.score,
                decomposition_required=response.query_processing.decomposition_required,
                number_of_subqueries=len(response.query_processing.sub_queries),
                rag_fusion_enabled=response.query_processing.rag_fusion_required,
                number_of_generated_queries=len(response.query_processing.generated_search_queries),
                selected_retrieval_strategy=response.query_processing.retrieval_strategy.value,
                knowledge_base_ids=response.execution_plan.knowledge_base_ids,
                tool_ids=response.execution_plan.tool_ids,
                overall_confidence=response.confidence.overall,
                decision_status=dstatus,
                fallback_reason=response.fallback_reason,
                processing_duration_ms=response.processing_duration_ms,
            )
            self.db_session.add(row)
            self.db_session.commit()
        except Exception:
            try:
                self.db_session.rollback()
            except Exception:
                pass
