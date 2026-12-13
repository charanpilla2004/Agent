"""Shared events module."""
from multi_agent_rag.shared.events.event_bus import (
    DocumentIngestionCompletedEvent,
    DocumentIngestionFailedEvent,
    DomainEvent,
    EventBus,
)

__all__ = [
    "DomainEvent",
    "DocumentIngestionCompletedEvent",
    "DocumentIngestionFailedEvent",
    "EventBus",
]

