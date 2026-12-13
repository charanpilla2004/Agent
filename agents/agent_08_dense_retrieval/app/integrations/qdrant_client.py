"""Compatibility wrapper exposing VectorStoreClient & Filter AST helpers for Qdrant/Chroma parity."""
from agents.agent_08_dense_retrieval.app.integrations.vector_store_client import (
    VectorStoreClient,
    compile_filter_to_chroma,
)

__all__ = ["VectorStoreClient", "compile_filter_to_chroma"]
