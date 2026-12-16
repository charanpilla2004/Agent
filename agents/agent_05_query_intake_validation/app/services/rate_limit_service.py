"""Stage 11: Distributed Sliding-Window Rate Limiting & Abuse Protection.
Uses atomic Redis sorted-set sliding windows when REDIS_URL is configured, with
configurable fail-open local sliding-window fallback or fail-closed strictness.
"""
from collections import deque
from dataclasses import dataclass
import asyncio
import math
import os
from pathlib import Path
import ssl
import threading
import time
from typing import Optional, Protocol
import uuid

from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.exceptions import (
    DependencyUnavailableError,
    RateLimitExceededError,
)
from agents.agent_05_query_intake_validation.app.core.logging import logger
from agents.agent_05_query_intake_validation.app.core.metrics import (
    DEPENDENCY_FAILURES_TOTAL,
    RATE_LIMITED_TOTAL,
)

# Atomic Redis Lua sliding-window counter:
# KEYS[1] = bucket key
# ARGV[1] = now_ms, ARGV[2] = window_ms, ARGV[3] = limit, ARGV[4] = unique_member
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
local cutoff = now - window

redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
local current = redis.call('ZCARD', key)
if current >= limit then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_ms = window
    if oldest[2] then
        retry_ms = math.max(1000, window - (now - tonumber(oldest[2])))
    end
    return {0, current, retry_ms}
end

redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window)
return {1, current + 1, window}
"""


class RateLimitBackend(Protocol):
    """Abstract backend for distributed or local sliding-window rate checks."""

    async def check_and_consume(self, key: str, limit: int, window_seconds: int) -> tuple[bool, int, int]:
        """Returns (allowed, remaining, retry_after_seconds)."""
        ...


class InMemorySlidingWindowBackend:
    """Thread-safe in-memory sliding window fallback for single-process dev/testing."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()

    async def check_and_consume(self, key: str, limit: int, window_seconds: int) -> tuple[bool, int, int]:
        now = time.monotonic()
        cutoff = now - float(window_seconds)
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                oldest = bucket[0]
                retry_sec = max(1, int(math.ceil(float(window_seconds) - (now - oldest))))
                return False, 0, retry_sec

            bucket.append(now)
            remaining = max(0, limit - len(bucket))
            return True, remaining, window_seconds


def resolve_redis_ca_bundle(explicit_ca_path: Optional[str] = None) -> Optional[str]:
    """Resolves a valid CA bundle path for verified TLS across macOS and Linux/Render."""
    explicit_candidates: list[Optional[str]] = [
        explicit_ca_path,
        getattr(settings, "REDIS_SSL_CA_CERTS", None),
    ]
    for path_str in explicit_candidates:
        if path_str and Path(path_str).is_file():
            return str(Path(path_str))

    try:
        import certifi

        ca_path = certifi.where()
        if ca_path and Path(ca_path).is_file():
            return ca_path
    except Exception:
        pass

    for path_str in (
        os.getenv("SSL_CERT_FILE"),
        os.getenv("REQUESTS_CA_BUNDLE"),
        "/etc/ssl/cert.pem",
        "/etc/ssl/certs/ca-certificates.crt",
    ):
        if path_str and Path(path_str).is_file():
            return str(Path(path_str))
    return None


def _is_ssl_cert_error(exc: BaseException) -> bool:
    cur: Optional[BaseException] = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError) or "CERTIFICATE_VERIFY_FAILED" in str(cur):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _sanitize_error_message(exc: BaseException) -> str:
    msg = str(exc or "").strip()
    # Mask any embedded credentials if an underlying client echoed a URL
    if "://" in msg and "@" in msg:
        prefix, rest = msg.split("://", 1)
        if "@" in rest:
            msg = f"{prefix}://***@{rest.split('@', 1)[1]}"
    return msg[:240]


class RedisSlidingWindowBackend:
    """Redis-backed distributed sliding-window rate limiter using atomic Lua execution."""

    def __init__(
        self,
        redis_url: str,
        timeout_seconds: float = 1.5,
        redis_client: Optional[object] = None,
        ssl_ca_certs: Optional[str] = None,
    ):
        self.redis_url = redis_url.strip()
        self.timeout_seconds = timeout_seconds
        self._explicit_client = redis_client
        self._ssl_ca_certs = ssl_ca_certs
        self._clients_by_loop: dict[int, tuple[Optional[object], object]] = {}

    def _build_connection_kwargs(self) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "socket_timeout": self.timeout_seconds,
            "socket_connect_timeout": self.timeout_seconds,
            "decode_responses": True,
        }
        if self.redis_url.lower().startswith("rediss://"):
            # Never disable certificate verification: enforce verified TLS with a valid CA bundle.
            kwargs["ssl_cert_reqs"] = "required"
            kwargs["ssl_check_hostname"] = True
            ca_bundle = resolve_redis_ca_bundle(self._ssl_ca_certs)
            if ca_bundle:
                kwargs["ssl_ca_certs"] = ca_bundle
        return kwargs

    def _get_client(self):
        if self._explicit_client is not None:
            return self._explicit_client

        try:
            running_loop = asyncio.get_running_loop()
            loop_key = id(running_loop)
        except RuntimeError:
            running_loop = None
            loop_key = 0

        # Prune clients bound to closed event loops to avoid id() reuse collisions
        stale_keys = [
            k
            for k, (lp, _) in self._clients_by_loop.items()
            if lp is not None and getattr(lp, "is_closed", lambda: False)()
        ]
        for k in stale_keys:
            self._clients_by_loop.pop(k, None)

        existing = self._clients_by_loop.get(loop_key)
        if existing is not None:
            return existing[1]

        import redis.asyncio as aioredis

        client = aioredis.from_url(self.redis_url, **self._build_connection_kwargs())
        self._clients_by_loop[loop_key] = (running_loop, client)
        return client

    async def close(self) -> None:
        clients = [cli for _, cli in self._clients_by_loop.values()]
        self._clients_by_loop.clear()
        for cli in clients:
            aclose = getattr(cli, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    pass

    async def ping(self) -> bool:
        client = self._get_client()
        return bool(await client.ping())

    async def check_and_consume(self, key: str, limit: int, window_seconds: int) -> tuple[bool, int, int]:
        client = self._get_client()
        now_ms = int(time.time() * 1000)
        window_ms = int(window_seconds * 1000)
        member = f"{now_ms}:{uuid.uuid4().hex[:8]}"
        result = await client.eval(_SLIDING_WINDOW_LUA, 1, key, now_ms, window_ms, limit, member)
        allowed = int(result[0]) == 1
        count = int(result[1])
        retry_ms = int(result[2])
        remaining = max(0, limit - count) if allowed else 0
        retry_after = max(1, int(math.ceil(retry_ms / 1000.0)))
        return allowed, remaining, retry_after


@dataclass(frozen=True)
class RateLimitResult:
    """Outcome of rate-limit evaluation containing HTTP response headers."""

    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int

    def to_headers(self) -> dict[str, str]:
        return {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Reset": str(self.reset_seconds),
        }


class RateLimitService:
    """Enforces per-user, per-tenant, and per-IP sliding-window limits with burst protection."""

    def __init__(
        self,
        backend: Optional[RateLimitBackend] = None,
        fallback_backend: Optional[InMemorySlidingWindowBackend] = None,
        enabled: Optional[bool] = None,
        per_user_limit: Optional[int] = None,
        per_tenant_limit: Optional[int] = None,
        per_ip_limit: Optional[int] = None,
        window_seconds: Optional[int] = None,
        burst_multiplier: Optional[float] = None,
        fail_open: Optional[bool] = None,
    ):
        self.enabled = settings.RATE_LIMIT_ENABLED if enabled is None else enabled
        self.per_user_limit = settings.RATE_LIMIT_PER_USER if per_user_limit is None else per_user_limit
        self.per_tenant_limit = settings.RATE_LIMIT_PER_TENANT if per_tenant_limit is None else per_tenant_limit
        self.per_ip_limit = settings.RATE_LIMIT_PER_IP if per_ip_limit is None else per_ip_limit
        self.window_seconds = settings.RATE_LIMIT_WINDOW_SECONDS if window_seconds is None else window_seconds
        self.burst_multiplier = settings.RATE_LIMIT_BURST_MULTIPLIER if burst_multiplier is None else burst_multiplier
        self.fail_open = settings.RATE_LIMIT_FAIL_OPEN if fail_open is None else fail_open
        self.fallback_backend = fallback_backend or InMemorySlidingWindowBackend()

        if backend is not None:
            self.backend: Optional[RateLimitBackend] = backend
        elif settings.REDIS_URL:
            self.backend = RedisSlidingWindowBackend(
                redis_url=settings.REDIS_URL,
                timeout_seconds=settings.REDIS_SOCKET_TIMEOUT_SECONDS,
                ssl_ca_certs=settings.REDIS_SSL_CA_CERTS,
            )
        else:
            self.backend = None

    async def _consume(self, key: str, limit: int, window_seconds: int) -> tuple[bool, int, int]:
        if self.backend is not None:
            try:
                return await self.backend.check_and_consume(key, limit, window_seconds)
            except Exception as exc:
                DEPENDENCY_FAILURES_TOTAL.labels(dependency="redis").inc()
                err_detail = _sanitize_error_message(exc)
                if _is_ssl_cert_error(exc):
                    logger.error(
                        "Redis TLS certificate verification failed for key %s (%s): %s. "
                        "Verify CA bundle path via certifi/REDIS_SSL_CA_CERTS.",
                        key,
                        type(exc).__name__,
                        err_detail,
                    )
                else:
                    logger.warning(
                        "Redis rate limiter failure for key %s (%s): %s",
                        key,
                        type(exc).__name__,
                        err_detail,
                    )
                if not self.fail_open:
                    raise DependencyUnavailableError(
                        code="RATE_LIMITER_UNAVAILABLE",
                        message="Rate limiting service is temporarily unavailable.",
                    ) from exc

        return await self.fallback_backend.check_and_consume(key, limit, window_seconds)

    async def enforce(
        self,
        *,
        user_id: str,
        tenant_id: str,
        client_ip: str,
    ) -> RateLimitResult:
        """Checks user, tenant, IP, and short-burst limits in order."""
        if not self.enabled:
            return RateLimitResult(
                allowed=True,
                limit=self.per_user_limit,
                remaining=self.per_user_limit,
                reset_seconds=self.window_seconds,
            )

        # Short-window burst cap (10-second burst cap scaled to user quota without starving low test quotas)
        burst_window = min(10, self.window_seconds)
        if self.per_user_limit <= 10:
            burst_limit = self.per_user_limit
        else:
            burst_limit = min(
                self.per_user_limit,
                max(10, int(math.ceil((self.per_user_limit / max(1, self.window_seconds / burst_window)) * self.burst_multiplier))),
            )

        checks = [
            ("burst", f"rl:agent05:burst:{tenant_id}:{user_id}", burst_limit, burst_window),
            ("user", f"rl:agent05:user:{tenant_id}:{user_id}", self.per_user_limit, self.window_seconds),
            ("tenant", f"rl:agent05:tenant:{tenant_id}", self.per_tenant_limit, self.window_seconds),
            ("ip", f"rl:agent05:ip:{client_ip}", self.per_ip_limit, self.window_seconds),
        ]

        user_remaining = self.per_user_limit
        user_reset = self.window_seconds

        for scope, key, limit, win in checks:
            allowed, remaining, retry_after = await self._consume(key, limit, win)
            if scope == "user":
                user_remaining = remaining
                user_reset = retry_after
            if not allowed:
                RATE_LIMITED_TOTAL.labels(scope=scope).inc()
                raise RateLimitExceededError(
                    message=f"Rate limit exceeded ({scope} quota). Retry in {retry_after}s.",
                    retry_after_seconds=retry_after,
                    details={
                        "scope": scope,
                        "limit": limit,
                        "window_seconds": win,
                        "retry_after_seconds": retry_after,
                    },
                )

        return RateLimitResult(
            allowed=True,
            limit=self.per_user_limit,
            remaining=user_remaining,
            reset_seconds=user_reset,
        )
