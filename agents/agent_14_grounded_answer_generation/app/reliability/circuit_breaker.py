"""Per-Provider 3-State Circuit Breaker Preventing Cascading Failures."""
import threading
import time
from typing import Dict

from agents.agent_14_grounded_answer_generation.app.config import settings
from agents.agent_14_grounded_answer_generation.app.exceptions import Agent14CircuitOpenError


class ProviderCircuitBreaker:
    """Thread-safe 3-state (CLOSED / OPEN / HALF_OPEN) circuit breaker scoped per provider name."""

    def __init__(
        self,
        *,
        failure_threshold: int = settings.CIRCUIT_BREAKER_THRESHOLD,
        recovery_seconds: float = settings.CIRCUIT_BREAKER_RESET_SECONDS,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_seconds = max(1.0, recovery_seconds)
        self._lock = threading.Lock()
        self._failures: Dict[str, int] = {}
        self._opened_at: Dict[str, float] = {}

    def check_allowed(self, provider: str) -> None:
        with self._lock:
            opened = self._opened_at.get(provider)
            if opened is None:
                return
            if (time.monotonic() - opened) >= self.recovery_seconds:
                # Transition to HALF_OPEN cleanly for a probe call
                del self._opened_at[provider]
                self._failures[provider] = max(0, self.failure_threshold - 1)
                return
            raise Agent14CircuitOpenError(f"Circuit breaker OPEN for provider '{provider}'.")

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._failures[provider] = 0
            self._opened_at.pop(provider, None)

    def record_failure(self, provider: str) -> None:
        with self._lock:
            cnt = self._failures.get(provider, 0) + 1
            self._failures[provider] = cnt
            if cnt >= self.failure_threshold:
                self._opened_at[provider] = time.monotonic()

    def is_open(self, provider: str) -> bool:
        with self._lock:
            opened = self._opened_at.get(provider)
            if opened is None:
                return False
            return (time.monotonic() - opened) < self.recovery_seconds
