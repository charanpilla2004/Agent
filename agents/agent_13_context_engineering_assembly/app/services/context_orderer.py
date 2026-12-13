"""Section 17: Lost-in-the-Middle-Aware & Structure-Preserving Context Ordering Service."""
from typing import Dict, List

from agents.agent_13_context_engineering_assembly.app.config.settings import settings
from agents.agent_13_context_engineering_assembly.app.schemas.context_schema import WorkingEvidence


class ContextOrderer:
    """Orders assembled context items cleanly while keeping rule-exception & conflict pairs grouped."""

    @staticmethod
    def _group_related(evidence: List[WorkingEvidence]) -> List[List[WorkingEvidence]]:
        """Groups items that belong to the same rule/exception/conflict or document section."""
        groups: List[List[WorkingEvidence]] = []
        used: set[int] = set()

        for i, item in enumerate(evidence):
            if i in used:
                continue
            grp = [item]
            used.add(i)
            for j in range(i + 1, len(evidence)):
                if j in used:
                    continue
                other = evidence[j]
                same_parent = bool(item.parent_chunk_id and item.parent_chunk_id == other.parent_chunk_id)
                shared_conf = bool(set(item.conflict_ids) & set(other.conflict_ids))
                rule_exc_pair = bool(
                    item.document_id == other.document_id
                    and (item.has_exception or other.has_exception)
                    and item.section_path == other.section_path
                )
                if same_parent or shared_conf or rule_exc_pair:
                    grp.append(other)
                    used.add(j)
            # Inside a group, sort procedurally / sequentially when chunk_index exists
            grp.sort(key=lambda x: (x.page_start or 0, x.chunk_index or 0, -x.priority_score))
            groups.append(grp)
        return groups

    @staticmethod
    def order(
        *,
        evidence: List[WorkingEvidence],
        strategy: str | None = None,
    ) -> List[WorkingEvidence]:
        if len(evidence) <= 1:
            return list(evidence)

        strat = (strategy or settings.DEFAULT_ORDERING_STRATEGY).strip().lower()
        groups = ContextOrderer._group_related(evidence)

        if strat == "chronological":
            groups.sort(key=lambda g: (g[0].effective_from or "9999-99-99", -(g[0].document_version or 0)))
            return [item for g in groups for item in g]

        if strat == "structural":
            groups.sort(key=lambda g: (g[0].document_id, g[0].page_start or 0, g[0].chunk_index or 0))
            return [item for g in groups for item in g]

        if strat in ("relevance_desc", "rule_exception_grouped"):
            groups.sort(key=lambda g: -max(x.priority_score for x in g))
            return [item for g in groups for item in g]

        # Default: Lost-in-the-middle-aware (highest priority at start AND end, secondary items in middle)
        groups.sort(key=lambda g: -max(x.priority_score for x in g))
        if len(groups) <= 2:
            return [item for g in groups for item in g]

        head: List[List[WorkingEvidence]] = []
        tail: List[List[WorkingEvidence]] = []
        for idx, g in enumerate(groups):
            if idx % 2 == 0:
                head.append(g)
            else:
                tail.insert(0, g)

        ordered_groups = head + tail
        return [item for g in ordered_groups for item in g]
