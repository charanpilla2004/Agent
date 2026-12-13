"""Retry helper utilities for network and resilient external calls."""
import asyncio
import functools
import time
from typing import Any, Callable, Type
from multi_agent_rag.services.agent_01_document_ingestion.app.monitoring.logger import logger


def async_retry(
    max_retries: int = 3,
    delay_seconds: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: tuple[Type[Exception], ...] = (Exception,),
):
    """Decorator to retry async functions with exponential backoff."""
    def decorator(func: Callable):
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any):
            delay = delay_seconds
            for attempt in range(1, max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_retries:
                        logger.error(
                            "Function %s failed after %d attempts. Error: %s",
                            func.__name__,
                            attempt,
                            e,
                        )
                        raise
                    logger.warning(
                        "Function %s failed attempt %d/%d with error: %s. Retrying in %.2fs...",
                        func.__name__,
                        attempt,
                        max_retries,
                        e,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    delay *= backoff_factor
        return wrapper
    return decorator


def sync_retry(
    max_retries: int = 3,
    delay_seconds: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: tuple[Type[Exception], ...] = (Exception,),
):
    """Decorator to retry synchronous functions with exponential backoff."""
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any):
            delay = delay_seconds
            for attempt in range(1, max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_retries:
                        logger.error(
                            "Sync function %s failed after %d attempts. Error: %s",
                            func.__name__,
                            attempt,
                            e,
                        )
                        raise
                    logger.warning(
                        "Sync function %s failed attempt %d/%d with error: %s. Retrying in %.2fs...",
                        func.__name__,
                        attempt,
                        max_retries,
                        e,
                        delay,
                    )
                    time.sleep(delay)
                    delay *= backoff_factor
        return wrapper
    return decorator

