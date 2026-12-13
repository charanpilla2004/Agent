"""Domain event bus for cross-agent communication."""
import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class DomainEvent(BaseModel):
    """Base domain event envelope."""
    event_id: str
    event_type: str
    aggregate_id: str
    tenant_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: dict[str, Any]


class DocumentIngestionCompletedEvent(DomainEvent):
    """Event emitted when Agent 1 finishes ingestion and creates a manifest."""
    event_type: str = "document.ingestion.completed"


class DocumentIngestionFailedEvent(DomainEvent):
    """Event emitted when document ingestion fails permanently."""
    event_type: str = "document.ingestion.failed"


class EventBus:
    """Pluggable asynchronous event bus interface supporting RabbitMQ and in-memory listeners."""

    def __init__(self, amqp_url: str | None = None):
        self.amqp_url = amqp_url
        self._handlers: dict[str, list[Callable[[DomainEvent], Any]]] = {}

    def subscribe(self, event_type: str, handler: Callable[[DomainEvent], Any]) -> None:
        """Register local listener for event."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)

    async def publish(self, event: DomainEvent) -> None:
        """Publish event to registered listeners and AMQP if configured."""
        logger.info(
            "Publishing domain event: %s for aggregate: %s",
            event.event_type,
            event.aggregate_id,
        )

        # Notify in-memory subscribers
        handlers = self._handlers.get(event.event_type, [])
        for handler in handlers:
            try:
                res = handler(event)
                if hasattr(res, "__await__"):
                    await res
            except Exception as e:
                logger.error("Error in local event handler: %s", e, exc_info=True)

        # Optionally publish to RabbitMQ / AMQP
        if self.amqp_url and not self.amqp_url.startswith("memory://"):
            try:
                import aio_pika
                connection = await aio_pika.connect_robust(self.amqp_url)
                async with connection:
                    channel = await connection.channel()
                    exchange = await channel.declare_exchange(
                        "multi_agent_rag.events",
                        aio_pika.ExchangeType.TOPIC,
                        durable=True,
                    )
                    message_body = json.dumps(event.model_dump(), default=str).encode("utf-8")
                    await exchange.publish(
                        aio_pika.Message(
                            body=message_body,
                            content_type="application/json",
                            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                        ),
                        routing_key=event.event_type,
                    )
            except ImportError:
                logger.warning("aio_pika is not installed. AMQP publish skipped.")
            except Exception as ex:
                logger.error("Failed to publish event to AMQP: %s", ex, exc_info=True)

