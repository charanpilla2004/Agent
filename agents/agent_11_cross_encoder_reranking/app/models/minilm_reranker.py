"""Optional Comparison Cross-Encoder Runner for cross-encoder/ms-marco-MiniLM-L-6-v2."""
from agents.agent_11_cross_encoder_reranking.app.models.bge_reranker import TransformersCrossEncoder


class MiniLMReranker(TransformersCrossEncoder):
    """Lightweight comparison & secondary-fallback Cross-Encoder."""
