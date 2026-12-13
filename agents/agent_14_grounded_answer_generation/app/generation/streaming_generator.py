"""Section 16: Async SSE Streaming Generator Supporting Provisional & Validated Modes, Heartbeats & Cancellation."""
import asyncio
import json
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from agents.agent_14_grounded_answer_generation.app.models.response_models import (
    Agent14GenerateResponse,
    GenerationStatus,
    SseEventPayload,
    StreamEventType,
)


def format_sse(payload: SseEventPayload) -> str:
    return f"event: {payload.event.value}\ndata: {json.dumps(payload.model_dump(mode='json'))}\n\n"


class StreamingGenerator:
    """Streams validated (default) or explicitly tagged provisional SSE events with cancellation & heartbeats."""

    @staticmethod
    async def stream_response(
        *,
        request_id: str,
        trace_id: str,
        validated_mode: bool,
        run_validated_fn: Callable[[], Awaitable[Agent14GenerateResponse]],
        raw_stream_factory: Optional[Callable[[], AsyncIterator[str]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
        heartbeat_seconds: float = 2.0,
    ) -> AsyncIterator[str]:
        seq = 0

        def next_evt(evt: StreamEventType, *, provisional: bool, data: dict) -> str:
            nonlocal seq
            seq += 1
            return format_sse(
                SseEventPayload(
                    event=evt,
                    sequence=seq,
                    request_id=request_id,
                    trace_id=trace_id,
                    provisional=provisional,
                    data=data,
                )
            )

        yield next_evt(
            StreamEventType.GENERATION_STARTED,
            provisional=not validated_mode,
            data={"validated_delivery": validated_mode},
        )

        if cancel_event and cancel_event.is_set():
            yield next_evt(StreamEventType.GENERATION_CANCELLED, provisional=True, data={"reason": "cancelled"})
            return

        # Mode 1: Provisional token delta streaming -> followed strictly by independent grounding verification
        if not validated_mode and raw_stream_factory is not None:
            try:
                async for delta in raw_stream_factory():
                    if cancel_event and cancel_event.is_set():
                        yield next_evt(StreamEventType.GENERATION_CANCELLED, provisional=True, data={"reason": "cancelled"})
                        return
                    yield next_evt(
                        StreamEventType.CONTENT_DELTA,
                        provisional=True,
                        data={"delta": delta, "status": "UNVALIDATED_PROVISIONAL"},
                    )
            except asyncio.CancelledError:
                yield next_evt(StreamEventType.GENERATION_CANCELLED, provisional=True, data={"reason": "client_disconnect"})
                return
            except Exception as exc:
                yield next_evt(StreamEventType.GENERATION_FAILED, provisional=True, data={"error": str(exc)})
                return

        # Validated delivery (always runs full verification pipeline before releasing final citations/status)
        yield next_evt(StreamEventType.VALIDATION_STARTED, provisional=not validated_mode, data={})

        try:
            task = asyncio.create_task(run_validated_fn())
            while not task.done():
                if cancel_event and cancel_event.is_set():
                    task.cancel()
                    yield next_evt(StreamEventType.GENERATION_CANCELLED, provisional=True, data={"reason": "cancelled"})
                    return
                done, _ = await asyncio.wait({task}, timeout=max(0.2, heartbeat_seconds))
                if not done:
                    yield next_evt(StreamEventType.HEARTBEAT, provisional=not validated_mode, data={"alive": True})

            resp = await task
        except asyncio.CancelledError:
            yield next_evt(StreamEventType.GENERATION_CANCELLED, provisional=True, data={"reason": "cancelled"})
            return
        except Exception as exc:
            yield next_evt(StreamEventType.GENERATION_FAILED, provisional=False, data={"error": str(exc)})
            return

        if resp.status == GenerationStatus.GENERATION_FAILED:
            yield next_evt(
                StreamEventType.GENERATION_FAILED,
                provisional=False,
                data={"limitations": resp.limitations},
            )
            return

        if validated_mode and resp.answer:
            # Stream verified answer in bounded safe chunks after grounding completed
            words = resp.answer.split(" ")
            step = max(6, len(words) // 4)
            for i in range(0, len(words), step):
                if cancel_event and cancel_event.is_set():
                    yield next_evt(StreamEventType.GENERATION_CANCELLED, provisional=False, data={"reason": "cancelled"})
                    return
                piece = " ".join(words[i : i + step]) + (" " if i + step < len(words) else "")
                yield next_evt(StreamEventType.CONTENT_DELTA, provisional=False, data={"delta": piece})

        for cit in resp.citations:
            yield next_evt(StreamEventType.CITATION, provisional=False, data=cit.model_dump(mode="json"))

        yield next_evt(
            StreamEventType.VALIDATION_COMPLETED,
            provisional=False,
            data=resp.validation_results.model_dump(mode="json"),
        )
        yield next_evt(
            StreamEventType.GENERATION_COMPLETED,
            provisional=False,
            data={"status": resp.status.value, "response": resp.model_dump(mode="json")},
        )
