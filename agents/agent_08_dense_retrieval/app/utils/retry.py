"""Exponential Backoff with Random Jitter and Circuit Breaker for Agent 8."""
import random
import threading
import time
from typing import Callable, Tuple, Type, TypeVar

T = TypeVar("T")


class CircuitBreakerOpenError(RuntimeError):
    """Raised when the circuit breaker is open due to sustained dependency failures."""


class CircuitBreaker:
    """Thread-safe circuit breaker protecting vector store and embedding calls."""

    def __init__(self, failure_threshold: int = 5, reset_timeout_seconds: float = 30.0):
        self.failure_threshold = max(1, failure_threshold)
        self.reset_timeout_seconds = max(0.5, reset_timeout_seconds)
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None

    def allow_request(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            if (time.monotonic() - self._opened_at) >= self.reset_timeout_seconds:
                # Half-open transition
                self._opened_at = None
                self._failures = max(0, self.failure_threshold - 1)
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 2,
    backoff_base: float = 0.05,
    retryable_exceptions: Tuple[Type[BaseException], ...] = (Exception,),
    circuit_breaker: CircuitBreaker | None = None,
    on_retry: Callable[[int, BaseException], None] | None = None,
) -> T:
    """Executes `fn` with bounded exponential backoff + full jitter."""
    if circuit_breaker and not circuit_breaker.allow_request():
        raise CircuitBreakerOpenError("Dense retrieval circuit breaker is open.")

    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            result = fn()
            if circuit_breaker:
                circuit_breaker.record_success()
            return result
        except retryable_exceptions as exc:
            last_exc = exc
            if circuit_breaker:
                circuit_breaker.record_failure()
            if attempt >= max_retries:
                break
            if on_retry:
                on_retry(attempt + 1, exc)
            delay = min(2.0, backoff_base * (2 ** attempt)) * (0.5 + random.random() * 0.5)
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc
