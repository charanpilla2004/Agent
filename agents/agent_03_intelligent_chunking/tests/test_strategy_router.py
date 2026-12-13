"""Tests for ChunkingStrategyRouter."""
import pytest
from agents.agent_03_intelligent_chunking.app.core.strategy_router import (
    ChunkingStrategyRouter,
)
from agents.agent_03_intelligent_chunking.app.schemas.chunk_schema import (
    ChunkingStrategy,
)
from agents.agent_03_intelligent_chunking.app.schemas.routing_schema import (
    ContentType,
)


def test_strategy_router_table():
    table_text = """| Metric | Q1 2026 | Q2 2026 |
| Revenue | $10M | $12M |
| Margin | 45% | 48% |
"""
    router = ChunkingStrategyRouter(default_chunk_size=500)
    chunks, decision = router.route_and_chunk(table_text)
    assert decision.selected_strategy == ChunkingStrategy.TABLE_AWARE
    assert len(chunks) > 0


def test_strategy_router_code():
    code_text = """
def calculate_ebitda(revenue: float, cogs: float, opex: float) -> float:
    \"\"\"Calculates EBITDA metric.\"\"\"
    gross_profit = revenue - cogs
    return gross_profit - opex
"""
    router = ChunkingStrategyRouter(default_chunk_size=500)
    chunks, decision = router.route_and_chunk(code_text)
    assert decision.selected_strategy == ChunkingStrategy.CODE_AWARE
    assert len(chunks) > 0


def test_strategy_router_prose():
    prose_text = "Standard enterprise software terms and conditions apply to all subscription plans."
    router = ChunkingStrategyRouter(default_chunk_size=500)
    chunks, decision = router.route_and_chunk(prose_text)
    assert decision.selected_strategy in (ChunkingStrategy.STRUCTURE_AWARE, ChunkingStrategy.RECURSIVE, ChunkingStrategy.SENTENCE_BASED)
    assert len(chunks) > 0

