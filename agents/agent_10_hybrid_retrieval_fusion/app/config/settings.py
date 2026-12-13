"""Centralized YAML + Env Settings Management for Agent 10 Hybrid Retrieval & Fusion."""
import math
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def load_fusion_defaults(yaml_path: Optional[Path] = None) -> Dict[str, Any]:
    target = yaml_path or (Path(__file__).resolve().parent / "fusion_defaults.yaml")
    if not target.exists():
        return {}
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return data.get("fusion", {}) if isinstance(data, dict) else {}


_YAML_DEFAULTS = load_fusion_defaults()


class Agent10Settings(BaseSettings):
    """Environment-driven settings overlayed cleanly atop fusion_defaults.yaml."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    AGENT_10_ENABLED: bool = bool(_YAML_DEFAULTS.get("enabled", True))
    AGENT_NAME: str = "Agent 10"
    SERVICE_NAME: str = "agent_10_hybrid_retrieval_fusion"
    AGENT_VERSION: str = "1.0.0"
    CONFIGURATION_VERSION: str = str(_YAML_DEFAULTS.get("configuration_version", "v1.0.0"))
    AGENT_10_HOST: str = "0.0.0.0"
    AGENT_10_PORT: int = 8010
    LOG_LEVEL: str = "INFO"

    FUSION_ALGORITHM: str = str(_YAML_DEFAULTS.get("algorithm", "weighted_rrf"))
    RRF_K: int = Field(default=int((_YAML_DEFAULTS.get("rrf") or {}).get("k", 60)), ge=1, le=10000)

    WEIGHT_DENSE: float = Field(default=float((_YAML_DEFAULTS.get("weights") or {}).get("dense", 0.6)), ge=0.0, le=100.0)
    WEIGHT_SPARSE: float = Field(default=float((_YAML_DEFAULTS.get("weights") or {}).get("sparse", 0.4)), ge=0.0, le=100.0)

    MAX_DENSE_RESULTS: int = Field(default=int((_YAML_DEFAULTS.get("limits") or {}).get("max_dense_results", 100)), ge=1, le=2000)
    MAX_SPARSE_RESULTS: int = Field(default=int((_YAML_DEFAULTS.get("limits") or {}).get("max_sparse_results", 100)), ge=1, le=2000)
    MAX_CANDIDATES: int = Field(default=int((_YAML_DEFAULTS.get("limits") or {}).get("max_candidates", 200)), ge=1, le=5000)
    DEFAULT_TOP_N: int = Field(default=int((_YAML_DEFAULTS.get("limits") or {}).get("top_n", 30)), ge=1, le=500)

    MULTI_QUERY_ENABLED: bool = bool((_YAML_DEFAULTS.get("multi_query") or {}).get("enabled", True))
    MULTI_QUERY_AGGREGATION: str = str((_YAML_DEFAULTS.get("multi_query") or {}).get("aggregation", "weighted_sum"))
    NORMALIZE_BY_QUERY_COUNT: bool = bool((_YAML_DEFAULTS.get("multi_query") or {}).get("normalize_by_query_count", False))
    QUERY_TYPE_WEIGHTS: Dict[str, float] = dict(
        (_YAML_DEFAULTS.get("multi_query") or {}).get("query_type_weights")
        or {
            "original": 1.25,
            "followup_resolution": 1.15,
            "rewritten": 1.0,
            "decomposed": 1.0,
            "subquestion": 1.0,
            "expanded": 0.85,
            "rag_fusion": 0.85,
            "multi_query": 0.85,
            "hyde": 0.75,
        }
    )

    SUBQUESTION_COVERAGE_ENABLED: bool = bool(
        (_YAML_DEFAULTS.get("subquestion_coverage") or {}).get("enabled", True)
    )
    MIN_CANDIDATES_PER_SUBQUESTION: int = Field(
        default=int((_YAML_DEFAULTS.get("subquestion_coverage") or {}).get("min_candidates_per_subquestion", 2)),
        ge=0,
        le=20,
    )

    ALLOW_PARTIAL_RESULTS: bool = bool((_YAML_DEFAULTS.get("failure_handling") or {}).get("allow_partial_results", True))
    FAIL_IF_BOTH_RETRIEVERS_FAIL: bool = bool((_YAML_DEFAULTS.get("failure_handling") or {}).get("fail_if_both_retrievers_fail", True))
    REJECT_MALFORMED_RECORDS: bool = bool((_YAML_DEFAULTS.get("failure_handling") or {}).get("reject_malformed_records", True))
    FUSION_TIMEOUT_SECONDS: float = Field(
        default=float((_YAML_DEFAULTS.get("failure_handling") or {}).get("timeout_seconds", 5.0)), ge=0.2, le=60.0
    )
    MAX_STALE_SECONDS: int = Field(
        default=int((_YAML_DEFAULTS.get("failure_handling") or {}).get("max_stale_seconds", 300)), ge=5, le=86400
    )
    CACHE_TTL_SECONDS: int = Field(default=300, ge=0, le=86400)

    @field_validator("WEIGHT_DENSE", "WEIGHT_SPARSE", mode="after")
    @classmethod
    def check_finite_weights(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v) or v < 0.0:
            raise ValueError("Fusion weights must be finite and non-negative.")
        return v


settings = Agent10Settings()
