"""Parent-Child Chunk Expansion Service with Strict Authorization Re-Validation."""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from agents.agent_08_dense_retrieval.app.api.schemas.request_schema import TrustedAuthorizationContext
from agents.agent_08_dense_retrieval.app.api.schemas.response_schema import RetrievedCandidate
from agents.agent_08_dense_retrieval.app.core.config import settings
from agents.agent_08_dense_retrieval.app.core.constants import RepresentationMode
from agents.agent_08_dense_retrieval.app.repositories.document_repository import DocumentRepository
from agents.agent_08_dense_retrieval.app.services.authorization_service import AuthorizationService


class ParentChildResolver:
    """Resolves parent chunks cleanly while keeping child content distinguishable & re-checking ACLs."""

    @staticmethod
    def resolve(
        db: Session,
        *,
        scope: TrustedAuthorizationContext,
        candidates: List[RetrievedCandidate],
        representation: RepresentationMode,
        parent_expansion_enabled: bool,
        chunks_storage_dir: Optional[Path] = None,
    ) -> Tuple[List[RetrievedCandidate], int, List[str]]:
        warnings: List[str] = []
        if not candidates:
            return candidates, 0, warnings

        if representation == RepresentationMode.CHILD or not parent_expansion_enabled:
            if representation != RepresentationMode.PARENT:
                return candidates, 0, warnings

        parent_ids = [c.parent_chunk_id for c in candidates if c.parent_chunk_id]
        if not parent_ids:
            return candidates, 0, warnings

        default_chunks_dir = chunks_storage_dir or Path("storage_data/chunks")
        loaded_parents = DocumentRepository.get_chunks_by_ids(
            db,
            scope.tenant_id,
            parent_ids,
            chunks_storage_dir=default_chunks_dir,
        )

        # Re-validate every resolved parent chunk before exposing its content
        authorized_parents: Dict[str, dict] = {}
        for pid, parent_data in loaded_parents.items():
            if AuthorizationService.is_parent_authorized(db, scope, parent_data):
                authorized_parents[pid] = parent_data
            else:
                warnings.append(f"Parent chunk '{pid}' denied by post-expansion authorization check.")

        expanded_count = 0
        updated: List[RetrievedCandidate] = []
        seen_parents_for_parent_only: set[str] = set()

        for cand in candidates:
            pid = cand.parent_chunk_id
            if not pid:
                updated.append(cand)
                continue

            parent_data = authorized_parents.get(pid)
            if parent_data is None:
                if pid not in loaded_parents:
                    warnings.append(
                        f"Parent chunk '{pid}' missing for child '{cand.chunk_id}'; preserved valid child chunk."
                    )
                updated.append(cand)
                continue

            raw_parent_text = str(parent_data.get("content") or "")
            if len(raw_parent_text) > settings.MAX_PARENT_CHARS:
                raw_parent_text = raw_parent_text[: settings.MAX_PARENT_CHARS] + "..."

            parent_section = parent_data.get("section_path")
            expanded_count += 1

            if representation == RepresentationMode.PARENT:
                # Deduplicate identical parents in explicit parent_only mode
                if pid in seen_parents_for_parent_only:
                    continue
                seen_parents_for_parent_only.add(pid)
                meta = cand.retrieval_metadata.model_copy(update={"representation": "parent"})
                updated.append(
                    cand.model_copy(
                        update={
                            "text": raw_parent_text,
                            "parent_text": raw_parent_text,
                            "parent_section": parent_section,
                            "retrieval_metadata": meta,
                        }
                    )
                )
            else:
                meta = cand.retrieval_metadata.model_copy(update={"representation": "child_with_parent"})
                updated.append(
                    cand.model_copy(
                        update={
                            "parent_text": raw_parent_text,
                            "parent_section": parent_section,
                            "retrieval_metadata": meta,
                        }
                    )
                )

        return updated, expanded_count, list(dict.fromkeys(warnings))
