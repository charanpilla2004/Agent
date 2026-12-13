"""Step 5 & 9: Batch Processor with Bounded Batching, Exponential Backoff & Checkpointing.
Handles batch embedding inference and reliable atomic upserting into the vector store.
"""
import asyncio
import logging
import random
import time
from typing import Any, Callable, Dict, List, Optional

from agents.agent_04_indexing_embedding.app.core.dense_embedder import DenseEmbedder
from agents.agent_04_indexing_embedding.app.core.index_validator import IndexValidator, VectorValidationError
from agents.agent_04_indexing_embedding.app.core.vector_router import VectorStoreRouter

logger = logging.getLogger(__name__)


class BatchProcessingError(RuntimeError):
    """Raised when a batch cannot be processed after maximum retries."""
    pass


class BatchProcessor:
    """Orchestrates bounded batch inference and fault-tolerant upserts."""

    def __init__(
        self,
        embedder: Optional[DenseEmbedder] = None,
        validator: Optional[IndexValidator] = None,
        router: Optional[VectorStoreRouter] = None,
        batch_size: int = 32,
        max_retries: int = 3,
        base_delay_sec: float = 0.1,
    ):
        self.embedder = embedder or DenseEmbedder()
        self.validator = validator or IndexValidator(expected_dimension=self.embedder.dimension)
        self.router = router or VectorStoreRouter()
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay_sec = base_delay_sec

    def _execute_with_retry(self, operation: Callable[[], Any], description: str) -> Any:
        """Executes a function with exponential backoff and randomized jitter."""
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return operation()
            except Exception as e:
                last_error = e
                if attempt == self.max_retries:
                    break
                jitter = random.uniform(0.01, 0.05)
                delay = (self.base_delay_sec * (2 ** (attempt - 1))) + jitter
                logger.warning(
                    "%s failed (attempt %d/%d): %s. Retrying in %.3fs...",
                    description, attempt, self.max_retries, e, delay
                )
                time.sleep(delay)

        raise BatchProcessingError(f"{description} failed after {self.max_retries} attempts: {last_error}")

    def process_and_upsert_batches(
        self,
        collection_name: str,
        prepared_chunks: List[Dict[str, Any]],
        on_progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """Batches chunks, generates dense vectors, validates, and upserts with progress checkpointing.
        
        Returns:
            Dict containing totals, durations, and status metrics.
        """
        total_chunks = len(prepared_chunks)
        if total_chunks == 0:
            return {
                "total_chunks": 0,
                "upserted_count": 0,
                "failed_count": 0,
                "duration_ms": 0.0,
            }

        start_time = time.perf_counter()
        processed_count = 0
        failed_count = 0

        # Split into bounded batches
        for batch_start in range(0, total_chunks, self.batch_size):
            batch_slice = prepared_chunks[batch_start : batch_start + self.batch_size]
            batch_texts = [c["embedding_text"] for c in batch_slice]

            # 1. Step 5: Batch Embedding Generation with retry
            try:
                vectors = self._execute_with_retry(
                    lambda: self.embedder.embed_batch(batch_texts, is_query=False),
                    description=f"Batch embedding [{batch_start}..{batch_start + len(batch_slice)}]",
                )
            except Exception as e:
                logger.error("Embedding generation fatal failure on batch: %s", e)
                failed_count += len(batch_slice)
                if on_progress_callback:
                    on_progress_callback(processed_count, failed_count)
                continue

            # 2. Step 6: Vector Validation
            is_valid, validation_errors = self.validator.validate_batch(vectors)
            if not is_valid:
                logger.error("Vector validation failure in batch: %s", validation_errors)
                failed_count += len(batch_slice)
                if on_progress_callback:
                    on_progress_callback(processed_count, failed_count)
                continue

            # 3. Assemble points for upsert
            points_to_upsert = []
            for chunk_data, vec in zip(batch_slice, vectors):
                point_id = chunk_data["point_id"]
                payload = chunk_data["payload"]
                points_to_upsert.append({
                    "id": point_id,
                    "vector": vec,
                    "payload": payload,
                })

            # 4. Step 9: Reliable Batch Upserting with retry
            try:
                upserted = self._execute_with_retry(
                    lambda: self.router.upsert_points(collection_name, points_to_upsert),
                    description=f"Batch upsert [{batch_start}..{batch_start + len(batch_slice)}]",
                )
                processed_count += upserted
            except Exception as e:
                logger.error("Batch upsert fatal failure: %s", e)
                failed_count += len(batch_slice)

            # Checkpoint progress callback
            if on_progress_callback:
                on_progress_callback(processed_count, failed_count)

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "total_chunks": total_chunks,
            "upserted_count": processed_count,
            "failed_count": failed_count,
            "duration_ms": duration_ms,
        }
