"""Module 11.4: Sub-Query DAG Dependency Builder & Topological Wave Scheduler."""
from collections import defaultdict, deque
from typing import Dict, List, Tuple

from agents.agent_06_query_intent_routing.app.schemas.decomposition import SubQuery


class DependencyBuilder:
    """Computes parallel execution waves and rejects cyclic/dangling sub-query dependencies."""

    @staticmethod
    def build_execution_waves(sub_queries: List[SubQuery]) -> Tuple[List[List[str]], List[str]]:
        """Runs Kahn's topological sort to produce ordered parallel execution waves.
        Returns (waves, errors). Non-empty errors means invalid or cyclic dependency graph.
        """
        if not sub_queries:
            return [], []

        id_map: Dict[str, SubQuery] = {sq.sub_query_id: sq for sq in sub_queries}
        errors: List[str] = []

        indegree: Dict[str, int] = {sq.sub_query_id: 0 for sq in sub_queries}
        children: Dict[str, List[str]] = defaultdict(list)

        for sq in sub_queries:
            for dep_id in sq.dependencies:
                if dep_id == sq.sub_query_id:
                    errors.append(f"Self-dependency detected on '{sq.sub_query_id}'.")
                    continue
                if dep_id not in id_map:
                    errors.append(f"Sub-query '{sq.sub_query_id}' references unknown dependency '{dep_id}'.")
                    continue
                children[dep_id].append(sq.sub_query_id)
                indegree[sq.sub_query_id] += 1

        if errors:
            return [], errors

        queue = deque([sid for sid, deg in indegree.items() if deg == 0])
        waves: List[List[str]] = []
        visited = 0

        while queue:
            wave_size = len(queue)
            current_wave: List[str] = []
            for _ in range(wave_size):
                sid = queue.popleft()
                current_wave.append(sid)
                visited += 1
                id_map[sid].execution_priority = len(waves) + 1
                for child_id in children.get(sid, []):
                    indegree[child_id] -= 1
                    if indegree[child_id] == 0:
                        queue.append(child_id)
            waves.append(current_wave)

        if visited != len(sub_queries):
            return [], ["Cyclic dependency detected in sub-query graph."]

        return waves, []
