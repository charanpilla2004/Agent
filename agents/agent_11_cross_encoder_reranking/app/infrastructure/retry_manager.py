"""Exponential Backoff + Jitter Retry Manager with Deadline Awareness."""
import random
import time
from typing import Callable, Tuple, Type, TypeVar

from agents.agent_11_cross_encoder_reranking.app.exceptions import Agent11Error

T = TypeVar("T")


class RetryManager:
    """Executes retryable calls respecting per-request wall-clock deadlines."""

    @staticmethod
    def run_with_retry(
        fn: Callable[[], T],
        *,
        max_retries: int = 2,
        backoff_base: float = 0.05,
        deadline_monotonic: float | None = None,
        retryable_exceptions: Tuple[Type[BaseException], ...] = (Exception,),
    ) -> T:
        last_exc: BaseException | None = None
        for attempt in range(max_retries + 1):
            try:
                return fn()
            except retryable_exceptions as exc:
                last_exc = exc
                if isinstance(exc, Agent11Error) and not exc.retryable:
                    raise
                if attempt >= max_retries:
                    break
                delay = min(1.5, backoff_base * (2 ** attempt)) * (0.5 + random.random() * 0.5)
                if deadline_monotonic is not None and (time.monotonic() + delay) >= deadline_monotonic:
                    break
                time.sleep(delay)

        assert last_exc is not None
        raise last_exc
