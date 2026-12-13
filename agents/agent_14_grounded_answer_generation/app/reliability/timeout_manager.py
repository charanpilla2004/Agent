"""Async Generation & Deadline Timeout Guard."""
import asyncio
from typing import Awaitable, TypeVar

from agents.agent_14_grounded_answer_generation.app.exceptions import Agent14TimeoutError

T = TypeVar("T")


class TimeoutManager:
    """Wraps async provider generation calls cleanly with enforced execution timeouts."""

    @staticmethod
    async def run_with_timeout(coro: Awaitable[T], *, timeout_seconds: float, label: str = "generation") -> T:
        try:
            return await asyncio.wait_for(coro, timeout=max(0.2, timeout_seconds))
        except asyncio.TimeoutError as exc:
            raise Agent14TimeoutError(f"{label} exceeded deadline of {timeout_seconds:.1f}s.") from exc
