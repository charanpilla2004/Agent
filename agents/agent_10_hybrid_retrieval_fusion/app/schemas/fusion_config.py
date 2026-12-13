"""Runtime Snapshot Configuration Schema for Agent 10 Fusion Strategies."""
from enum import Enum
import math
from typing import Dict
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.agent_10_hybrid_retrieval_fusion.app.config.settings import settings


class FusionAlgorithm(str, Enum):
    RRF = "rrf"
    WEIGHTED_RRF = "weighted_rrf"


class AggregationPolicy(str, Enum):
    SUM = "sum"
    AVERAGE = "average"
    WEIGHTED_SUM = "weighted_sum"


class ScoreNormalizationMode(str, Enum):
    NONE = "none"
    MIN_MAX = "min_max"
    Z_SCORE = "z_score"


class FusionRuntimeConfig(BaseModel):
    """Immutable per-request snapshot isolating in-flight requests from config changes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    algorithm: FusionAlgorithm = FusionAlgorithm(settings.FUSION_ALGORITHM)
    rrf_k: int = Field(default=settings.RRF_K, ge=1, le=10000)
    dense_weight: float = Field(default=settings.WEIGHT_DENSE, ge=0.0, le=100.0)
    sparse_weight: float = Field(default=settings.WEIGHT_SPARSE, ge=0.0, le=100.0)
    top_n: int = Field(default=settings.DEFAULT_TOP_N, ge=1, le=500)
    max_dense_results: int = Field(default=settings.MAX_DENSE_RESULTS, ge=1, le=2000)
    max_sparse_results: int = Field(default=settings.MAX_SPARSE_RESULTS, ge=1, le=2000)
    max_candidates: int = Field(default=settings.MAX_CANDIDATES, ge=1, le=5000)
    aggregation_policy: AggregationPolicy = AggregationPolicy(settings.MULTI_QUERY_AGGREGATION)
    normalize_by_query_count: bool = settings.NORMALIZE_BY_QUERY_COUNT
    subquestion_coverage_enabled: bool = settings.SUBQUESTION_COVERAGE_ENABLED
    min_candidates_per_subquestion: int = Field(default=settings.MIN_CANDIDATES_PER_SUBQUESTION, ge=0, le=20)
    allow_partial_results: bool = settings.ALLOW_PARTIAL_RESULTS
    fail_if_both_retrievers_fail: bool = settings.FAIL_IF_BOTH_RETRIEVERS_FAIL
    reject_malformed_records: bool = settings.REJECT_MALFORMED_RECORDS
    experimental_score_normalization: ScoreNormalizationMode = ScoreNormalizationMode.NONE
    fallback_uniform_when_zero_weights: bool = True
    configuration_version: str = settings.CONFIGURATION_VERSION
    query_type_weights: Dict[str, float] = Field(default_factory=lambda: dict(settings.QUERY_TYPE_WEIGHTS))

    @field_validator("dense_weight", "sparse_weight", mode="after")
    @classmethod
    def check_finite(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v) or v < 0.0:
            raise ValueError("Weights must be finite non-negative numbers.")
        return float(v)
