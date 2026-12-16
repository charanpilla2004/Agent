"""Request context & payload size protection middleware for Agent 05."""
from datetime import datetime, timezone
import json
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.monitoring.logger import correlation_id_ctx
from agents.agent_05_query_intake_validation.app.core.config import settings
from agents.agent_05_query_intake_validation.app.core.logging import request_id_ctx, trace_id_ctx
from agents.agent_05_query_intake_validation.app.middleware.tracing import build_trace_context
from agents.agent_05_query_intake_validation.app.services.request_id_service import RequestIdService


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns request_id/trace_id early and enforces HTTP request payload byte caps."""

    async def dispatch(self, request: Request, call_next):
        is_agent5_chat = (
            request.url.path.startswith("/api/v1/chat/messages")
            or request.url.path.startswith("/api/v1/chat/conversations")
            or request.url.path.startswith("/api/v1/conversations")
        )
        req_id = request.headers.get("X-Request-ID") or RequestIdService.generate_request_id()
        trace_id, _, traceparent = build_trace_context(request.headers.get("traceparent"))
        corr_id = request.headers.get("X-Correlation-ID") or req_id

        request.state.request_id = req_id
        request.state.trace_id = trace_id
        request.state.traceparent = traceparent
        request.state.correlation_id = corr_id
        request.state.received_at = datetime.now(timezone.utc)

        tok_req = request_id_ctx.set(req_id)
        tok_trc = trace_id_ctx.set(trace_id)
        tok_cor = correlation_id_ctx.set(corr_id)

        try:
            if is_agent5_chat and request.method in {"POST", "PUT", "PATCH"}:
                content_length = request.headers.get("content-length")
                if content_length:
                    try:
                        declared_size = int(content_length)
                        if declared_size > settings.MAX_PAYLOAD_BYTES:
                            return JSONResponse(
                                status_code=413,
                                content={
                                    "request_id": req_id,
                                    "trace_id": trace_id,
                                    "status": "REJECTED",
                                    "error": {
                                        "code": "PAYLOAD_TOO_LARGE",
                                        "message": f"Request payload exceeds maximum limit of {settings.MAX_PAYLOAD_BYTES} bytes.",
                                        "details": {"max_payload_bytes": settings.MAX_PAYLOAD_BYTES},
                                    },
                                },
                                headers={"X-Request-ID": req_id, "traceparent": traceparent},
                            )
                    except ValueError:
                        pass

                body = await request.body()
                if len(body) > settings.MAX_PAYLOAD_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "request_id": req_id,
                            "trace_id": trace_id,
                            "status": "REJECTED",
                            "error": {
                                "code": "PAYLOAD_TOO_LARGE",
                                "message": f"Request payload exceeds maximum limit of {settings.MAX_PAYLOAD_BYTES} bytes.",
                                "details": {"max_payload_bytes": settings.MAX_PAYLOAD_BYTES},
                            },
                        },
                        headers={"X-Request-ID": req_id, "traceparent": traceparent},
                    )

            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Trace-ID"] = trace_id
            response.headers["traceparent"] = traceparent
            return response
        finally:
            request_id_ctx.reset(tok_req)
            trace_id_ctx.reset(tok_trc)
            correlation_id_ctx.reset(tok_cor)
