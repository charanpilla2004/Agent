"""Bounded Async Retry Manager with Exponential Backoff + Jitter (Transient Errors Only)."""
import asyncio
import random
from typing import Awaitable, Callable, TypeVar

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.exceptions import Agent14Error

T = TypeVar("T")


class RetryManager:
    """Retries transient provider/network errors with bounded backoff & jitter; never retries permanent errors."""

    @staticmethod
    async def execute(
        fn: Callable[[], Awaitable[T]],
        *,
        max_retries: int = settings.MAX_RETRIES_PER_PROVIDER,
        base_delay: float = settings.RETRY_BASE_SECONDS,
        on_retry: Callable[[int, Exception], None] | None = None,
    ) -> T:
        attempts = max(0, min(5, max_retries)) + 1
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                return await fn()
            except Agent14Error as exc:
                last_exc = exc
                if not exc.transient or attempt >= attempts:
                    raise
                if on_retry:
                    on_retry(attempt, exc)
                jitter = random.uniform(0.0, base_delay * 0.5)
                delay = min(4.0, (base_delay * (2 ** (attempt - 1))) + jitter)
                await asyncio.sleep(delay)
            except Exception as exc:
                last_exc = exc
                raise

        assert last_exc is not None
        raise last_exc
