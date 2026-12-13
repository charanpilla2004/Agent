"""Abstract Base Cross-Encoder Reranker Interface for Agent 11."""
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

from agents.agent_11_cross_encoder_reranking.app.schemas.model_schema import RerankerModelInfo


class BaseReranker(ABC):
    """Provider-independent contract for Cross-Encoder models."""

    @abstractmethod
    def load_model(self) -> None:
        """Loads tokenizer & sequence-classification weights once per worker."""

    @abstractmethod
    def predict(self, query: str, document: str) -> float:
        """Scores a single (query, document) pair returning finite raw logit/relevance score."""

    @abstractmethod
    def predict_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """Scores a batch of (query, document) pairs preserving exact ordering."""

    @abstractmethod
    def get_model_info(self) -> RerankerModelInfo:
        """Returns pinned revision, device, precision & load status."""

    @abstractmethod
    def health_check(self) -> bool:
        """Verifies loaded weights & tokenizer are operational."""

    @abstractmethod
    def unload_model(self) -> None:
        """Releases model & tokenizer references cleanly."""

    def get_tokenizer(self) -> Optional[Any]:
        return None
