"""NetworkX DAG Dependency Builder & Cycle Detector for Multi-Hop & Decomposed Queries."""
from typing import Dict, List, Tuple
import networkx as nx

from agents.agent_07_query_transformation_decomposition.app.schemas.query_plan_schema import (
    MultiHopStep,
)
from agents.agent_07_query_transformation_decomposition.app.schemas.transformation_schema import (
    TransformedQueryRecord,
)


class TransformationDependencyBuilder:
    """Constructs directed dependency graphs and topological execution waves via NetworkX."""

    @staticmethod
    def build_waves(
        *,
        queries: List[TransformedQueryRecord],
        hop_steps: List[MultiHopStep] | None = None,
    ) -> Tuple[List[List[str]], Dict[str, List[str]], bool, bool, List[str]]:
        """Returns (execution_waves, dependencies_map, dag_valid, cycle_detected, errors)."""
        graph = nx.DiGraph()
        dep_map: Dict[str, List[str]] = {}
        errors: List[str] = []

        for q in queries:
            if not q.retrieval_enabled:
                continue
            graph.add_node(q.query_id)
            dep_map[q.query_id] = list(q.dependencies)

        if hop_steps:
            for step in hop_steps:
                graph.add_node(step.query_id)
                dep_map[step.query_id] = list(step.dependencies)

        known_nodes = set(graph.nodes)
        for node_id, deps in dep_map.items():
            for dep_id in deps:
                if dep_id == node_id:
                    errors.append(f"Self-dependency on '{node_id}'.")
                    return [], dep_map, False, True, errors
                if dep_id not in known_nodes:
                    errors.append(f"Missing dependency target '{dep_id}' referenced by '{node_id}'.")
                    return [], dep_map, False, False, errors
                graph.add_edge(dep_id, node_id)

        if not nx.is_directed_acyclic_graph(graph):
            errors.append("Cycle detected in transformation dependency DAG.")
            return [], dep_map, False, True, errors

        waves = [sorted(list(gen)) for gen in nx.topological_generations(graph)]
        return waves, dep_map, True, False, []
