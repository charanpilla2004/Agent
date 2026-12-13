"""Embedding Provider Integration reusing Agent 04 DenseEmbedder (query-only, zero doc re-embedding)."""
from typing import Dict, List

from agents.agent_04_indexing_embedding.app.core.dense_embedder import DenseEmbedder


class Agent8EmbeddingProvider:
    """Thread-safe wrapper reusing Agent 04 DenseEmbedder per configured model_name."""

    def __init__(self):
        self._instances: Dict[str, DenseEmbedder] = {}

    def get_embedder(self, model_name: str, dimensions: int) -> DenseEmbedder:
        key = f"{model_name}:{dimensions}"
        if key not in self._instances:
            self._instances[key] = DenseEmbedder(model_name=model_name, dimension=dimensions)
        return self._instances[key]

    def embed_query(
        self,
        *,
        text: str,
        model_name: str,
        dimensions: int,
        query_instruction: str = "",
    ) -> List[float]:
        embedder = self.get_embedder(model_name, dimensions)
        # Honor configured model instruction if custom override differs
        if query_instruction and not embedder.query_instruction:
            embedder.query_instruction = query_instruction
        return embedder.embed_text(text, is_query=True)

    def embed_queries_batch(
        self,
        *,
        texts: List[str],
        model_name: str,
        dimensions: int,
    ) -> List[List[float]]:
        if not texts:
            return []
        embedder = self.get_embedder(model_name, dimensions)
        return embedder.embed_batch(texts, is_query=True)
