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


@pytest.mark.anyio
async def test_upstash_rediss_uses_verified_certifi_tls():
    import certifi
    from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
        RedisSlidingWindowBackend,
        resolve_redis_ca_bundle,
    )

    resolved_ca = resolve_redis_ca_bundle()
    assert resolved_ca == certifi.where()

    backend = RedisSlidingWindowBackend(
        redis_url="rediss://default:secret_token@kind-shepherd.upstash.io:6379",
        timeout_seconds=2.0,
    )
    kwargs = backend._build_connection_kwargs()
    assert kwargs["ssl_cert_reqs"] == "required"
    assert kwargs["ssl_check_hostname"] is True
    assert kwargs["ssl_ca_certs"] == certifi.where()

    plain_backend = RedisSlidingWindowBackend(redis_url="redis://localhost:6379/0")
    plain_kwargs = plain_backend._build_connection_kwargs()
    assert "ssl_cert_reqs" not in plain_kwargs


@pytest.mark.anyio
async def test_ssl_certificate_failure_handling_and_redacted_logging(caplog):
    import logging
    import ssl
    from agents.agent_05_query_intake_validation.app.services.rate_limit_service import (
        RedisSlidingWindowBackend,
    )

    class FailingSslRedisClient:
        async def eval(self, *args, **kwargs):
            raise ssl.SSLCertVerificationError(
                1,
                "[SSL: CERTIFICATE_VERIFY_FAILED] unable to get local issuer certificate for rediss://default:supersecret@example.upstash.io:6379",
            )

    backend = RedisSlidingWindowBackend(
        redis_url="rediss://default:supersecret@example.upstash.io:6379",
        redis_client=FailingSslRedisClient(),
    )

    limiter_open = RateLimitService(
        backend=backend,
        fallback_backend=InMemorySlidingWindowBackend(),
        per_user_limit=5,
        fail_open=True,
    )
    with caplog.at_level(logging.ERROR):
        res = await limiter_open.enforce(user_id="U1", tenant_id="T1", client_ip="10.0.0.1")
    assert res.allowed
    assert "supersecret" not in caplog.text
    assert "certificate verification failed" in caplog.text.lower()

    limiter_closed = RateLimitService(
        backend=backend,
        fallback_backend=InMemorySlidingWindowBackend(),
        per_user_limit=5,
        fail_open=False,
    )
    with pytest.raises(DependencyUnavailableError) as exc:
        await limiter_closed.enforce(user_id="U1", tenant_id="T1", client_ip="10.0.0.1")
    assert exc.value.code == "RATE_LIMITER_UNAVAILABLE"


def test_health_ready_handles_redis_ping_and_ssl_errors(monkeypatch):
    import ssl
    from fastapi.testclient import TestClient
    from backend.main import app
    from agents.agent_05_query_intake_validation.app.api import health_routes

    class HealthyBackend:
        def __init__(self, **kwargs):
            pass

        async def ping(self):
            return True

        async def close(self):
            pass

    monkeypatch.setattr(health_routes.settings, "REDIS_URL", "rediss://default:tok@upstash.test:6379")
    monkeypatch.setattr(health_routes, "RedisSlidingWindowBackend", HealthyBackend)
    client = TestClient(app)
    r_ok = client.get("/api/v1/agent5/health/ready")
    assert r_ok.status_code == 200
    assert r_ok.json()["checks"]["redis"] == "ok"

    class SslFailBackend(HealthyBackend):
        async def ping(self):
            raise ssl.SSLCertVerificationError(1, "unable to get local issuer certificate")

    monkeypatch.setattr(health_routes, "RedisSlidingWindowBackend", SslFailBackend)
    r_err = client.get("/api/v1/agent5/health/ready")
    assert r_err.status_code == 200  # fail-open readiness when RATE_LIMIT_FAIL_OPEN=True
    assert r_err.json()["checks"]["redis"] == "error: SSLCertVerificationError"
