"""Celery tasks for final manifest verification and cross-agent event publication."""
import asyncio
from typing import Any
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger
from multi_agent_rag.services.agent_01_document_ingestion.app.tasks.celery_app import celery_app
from multi_agent_rag.shared.events.event_bus import (
    DocumentIngestionCompletedEvent,
    EventBus,
)


@celery_app.task(name="tasks.notify_downstream_agent_task")
def notify_downstream_agent_task(
    document_id: str,
    tenant_id: str,
    manifest_uri: str,
) -> bool:
    """Emits cross-agent event signaling that document manifest is ready for Agent 2."""
    logger.info("Notifying downstream Agent 2 for document %s", document_id)
    event_bus = EventBus()

    event = DocumentIngestionCompletedEvent(
        event_id=f"evt_{document_id}",
        aggregate_id=document_id,
        tenant_id=tenant_id,
        payload={
            "document_id": document_id,
            "manifest_uri": manifest_uri,
            "ready_for_chunking": True,
        },
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(event_bus.publish(event))
    finally:
        loop.close()

    return True

