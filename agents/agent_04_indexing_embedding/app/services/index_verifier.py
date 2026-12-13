"""Step 10: Index Verification & Reconciliation Engine.
Verifies point counts, samples payloads, and validates index integrity before completing jobs.
"""
import logging
from typing import Any, Dict, List, Optional

from agents.agent_04_indexing_embedding.app.core.vector_router import VectorStoreRouter

logger = logging.getLogger(__name__)


class IndexVerifier:
    """Verifies vector storage integrity, point counts, and metadata payload fidelity."""

    def __init__(self, router: Optional[VectorStoreRouter] = None):
        self.router = router or VectorStoreRouter()

    def verify_index(
        self,
        collection_name: str,
        tenant_id: str,
        document_id: str,
        expected_points: int,
        sample_point_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Performs full post-indexing audit and verification."""
        actual_count = self.router.count(
            collection_name=collection_name,
            tenant_id=tenant_id,
            document_id=document_id,
            is_active=True,
        )

        count_matches = (actual_count >= expected_points)
        sample_passed = True
        sample_details = []

        if sample_point_ids:
            sampled_points = self.router.get_points(collection_name, sample_point_ids[:5])
            if len(sampled_points) < min(len(sample_point_ids), 5):
                sample_passed = False
            for p in sampled_points:
                payload = p.get("payload", {})
                has_text = bool(payload.get("text"))
                has_doc = (payload.get("document_id") == document_id)
                if not (has_text and has_doc):
                    sample_passed = False
                sample_details.append({
                    "point_id": p.get("id"),
                    "valid_payload": has_text and has_doc,
                    "token_count": payload.get("token_count", 0),
                })

        overall_passed = count_matches and sample_passed

        logger.info(
            "Index verification for doc %s in %s: expected=%d, actual=%d, passed=%s",
            document_id, collection_name, expected_points, actual_count, overall_passed
        )

        return {
            "reconciliation_passed": overall_passed,
            "expected_count": expected_points,
            "actual_count": actual_count,
            "sample_check_passed": sample_passed,
            "samples": sample_details,
        }
