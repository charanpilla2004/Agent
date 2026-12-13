"""Model Configuration Definitions & Pinned Revisions for Agent 11 Cross-Encoder Reranking."""
from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict, Field


class ThresholdPolicy(str, Enum):
    STRICT_FILTER = "STRICT_FILTER"
    FALLBACK_TO_FUSION = "FALLBACK_TO_FUSION"
    RETURN_LOW_CONFIDENCE = "RETURN_LOW_CONFIDENCE"
    PASS_UNFILTERED_WITH_WARNING = "PASS_UNFILTERED_WITH_WARNING"


class ModelDeploymentStatus(str, Enum):
    ACTIVE = "ACTIVE"
    CANARY = "CANARY"
    SHADOW = "SHADOW"
    DEPRECATED = "DEPRECATED"
    INACTIVE = "INACTIVE"


class RerankerModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    model_name: str
    model_revision: str
    tokenizer_revision: str
    artifact_digest: str
    max_seq_length: int = Field(..., ge=32, le=8192)
    precision: str = "fp32"  # fp32 | fp16 | bf16
    provider: str = "huggingface_transformers"
    deployment_version: str = "v1.0.0"
    status: ModelDeploymentStatus = ModelDeploymentStatus.ACTIVE
    config_version: str = "v1.0.0"
    apply_sigmoid: bool = True
    default_threshold: float = 0.0
    normalized_threshold: float = 0.35


PINNED_RERANKER_MODELS: Dict[str, Dict[str, Any]] = {
    "reranker-bge-v2-m3": {
        "model_id": "reranker-bge-v2-m3",
        "model_name": "BAAI/bge-reranker-v2-m3",
        "model_revision": "953cbf346041094c6684f600e6ed8e15df810a28",
        "tokenizer_revision": "953cbf346041094c6684f600e6ed8e15df810a28",
        "artifact_digest": "sha256:pinned-bge-reranker-v2-m3-v1",
        "max_seq_length": 1024,
        "precision": "fp32",
        "provider": "huggingface_transformers",
        "deployment_version": "1.0.0",
        "status": ModelDeploymentStatus.ACTIVE,
        "config_version": "v1.0.0",
        "apply_sigmoid": True,
        "default_threshold": -2.0,
        "normalized_threshold": 0.12,
    },
    "reranker-ms-marco-minilm-l6": {
        "model_id": "reranker-ms-marco-minilm-l6",
        "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "model_revision": "c5ee24cb16019beea0893ab7796b1df96625c6b8",
        "tokenizer_revision": "c5ee24cb16019beea0893ab7796b1df96625c6b8",
        "artifact_digest": "sha256:pinned-ms-marco-minilm-l6-v2",
        "max_seq_length": 512,
        "precision": "fp32",
        "provider": "huggingface_transformers",
        "deployment_version": "1.0.0",
        "status": ModelDeploymentStatus.CANARY,
        "config_version": "v1.0.0",
        "apply_sigmoid": True,
        "default_threshold": -1.5,
        "normalized_threshold": 0.18,
    },
}
