"""Pydantic v2 Model Registry & Telemetry Metadata Schemas for Agent 11."""
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field


class RerankerModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    model_name: str
    model_revision: str
    tokenizer_revision: str
    max_seq_length: int
    precision: str
    device: str = "cpu"
    provider: str = "huggingface_transformers"
    status: str = "ACTIVE"
    loaded: bool = False
    config_version: str = "v1.0.0"


class ResourceSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_memory_mb: float = 0.0
    peak_memory_mb: float = 0.0
    device: str = "cpu"
    cuda_allocated_mb: Optional[float] = None
