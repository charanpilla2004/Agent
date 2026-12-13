"""Tests for Stage 11: Sliding-Window Rate Limiting & Redis Failure Modes."""
import pytest
from agents.agent_05_query_intake_validation.app.core.exceptions import (
    DependencyUnavailableError,
    RateLimitExceededError,
)
from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
    InMemorySlidingWindowBackend,
    RateLimitService,
)


@pytest.mark.anyio
async def test_per_user_rate_limit_and_retry_after():
    limiter = RateLimitService(
        backend=None,
        fallback_backend=InMemorySlidingWindowBackend(),
        per_user_limit=3,
        per_tenant_limit=100,
        per_ip_limit=100,
        window_seconds=60,
        burst_multiplier=2.0,
    )
    for _ in range(3):
        res = await limiter.enforce(user_id="U1", tenant_id="T1", client_ip="10.0.0.1")
        assert res.allowed

    with pytest.raises(RateLimitExceededError) as exc:
        await limiter.enforce(user_id="U1", tenant_id="T1", client_ip="10.0.0.1")
    assert exc.value.http_status == 429
    assert exc.value.retry_after_seconds >= 1


@pytest.mark.anyio
async def test_per_tenant_isolation_in_rate_limiter():
    limiter = RateLimitService(
        backend=None,
        fallback_backend=InMemorySlidingWindowBackend(),
        per_user_limit=5,
        per_tenant_limit=2,
        per_ip_limit=100,
        window_seconds=60,
        burst_multiplier=2.0,
    )
    await limiter.enforce(user_id="U1", tenant_id="T1", client_ip="10.0.0.1")
    await limiter.enforce(user_id="U2", tenant_id="T1", client_ip="10.0.0.2")

    with pytest.raises(RateLimitExceededError) as exc:
        await limiter.enforce(user_id="U3", tenant_id="T1", client_ip="10.0.0.3")
    assert exc.value.details["scope"] == "tenant"

    # Separate tenant remains unaffected
    res = await limiter.enforce(user_id="U9", tenant_id="T2", client_ip="10.0.0.4")
    assert res.allowed


@pytest.mark.anyio
async def test_redis_unavailable_fail_open_vs_fail_closed():
    class BrokenRedisBackend:
        async def check_and_consume(self, key: str, limit: int, window_seconds: int):
            raise ConnectionError("Redis connection refused")

    limiter_open = RateLimitService(
        backend=BrokenRedisBackend(),
        fallback_backend=InMemorySlidingWindowBackend(),
        per_user_limit=5,
        fail_open=True,
    )
    res = await limiter_open.enforce(user_id="U1", tenant_id="T1", client_ip="127.0.0.1")
    assert res.allowed

    limiter_closed = RateLimitService(
        backend=BrokenRedisBackend(),
        fallback_backend=InMemorySlidingWindowBackend(),
        per_user_limit=5,
        fail_open=False,
    )
    with pytest.raises(DependencyUnavailableError) as exc:
        await limiter_closed.enforce(user_id="U1", tenant_id="T1", client_ip="127.0.0.1")
    assert exc.value.code == "RATE_LIMITER_UNAVAILABLE"


@pytest.mark.anyio
async def test_redis_backend_eval_integration():
    from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
        RedisSlidingWindowBackend,
    )

    calls = []

    class MockRedis:
        async def ping(self):
            return True

        async def eval(self, script, numkeys, key, now_ms, window_ms, limit, member):
            calls.append((key, limit))
            if len(calls) > limit:
                return [0, limit, window_ms]
            return [1, len(calls), window_ms]

    backend = RedisSlidingWindowBackend(redis_url="redis://localhost:6379/0", redis_client=MockRedis())
    assert await backend.ping() is True
    limiter = RateLimitService(
        backend=backend,
        per_user_limit=2,
        per_tenant_limit=10,
        per_ip_limit=10,
        window_seconds=60,
    )
    res1 = await limiter.enforce(user_id="U1", tenant_id="T1", client_ip="10.0.0.1")
    assert res1.allowed

