"""LangGraph Workflow Builder & Compatible StateGraph Execution Engine for Agent 06.

Uses `langgraph.graph.StateGraph` natively whenever `langgraph` is installed,
and provides an API-identical conditional state machine when running without the optional package.
"""
from typing import Any, Callable, Dict, Optional

from agents.agent_06_query_intent_routing.app.orchestration.nodes import Agent6GraphNodes
from agents.agent_06_query_intent_routing.app.orchestration.state import Agent6GraphState

try:
    from langgraph.graph import END as _LG_END, StateGraph as _LGStateGraph
    HAS_LANGGRAPH = True
except ImportError:
    HAS_LANGGRAPH = False
    _LG_END = "__end__"
    _LGStateGraph = None


class ConditionalStateGraph:
    """Lightweight LangGraph-compatible conditional workflow compiler & runner."""

    END = "__end__"

    def __init__(self, _state_schema: Any = None):
        self._nodes: Dict[str, Callable[[Agent6GraphState], Dict[str, Any]]] = {}
        self._edges: Dict[str, str] = {}
        self._cond_edges: Dict[str, tuple[Callable[[Agent6GraphState], str], Dict[str, str]]] = {}
        self._entry_point: Optional[str] = None

    def add_node(self, name: str, fn: Callable[[Agent6GraphState], Dict[str, Any]]) -> None:
        self._nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self._entry_point = name

    def add_edge(self, src: str, dst: str) -> None:
        self._edges[src] = dst

    def add_conditional_edges(
        self,
        src: str,
        router_fn: Callable[[Agent6GraphState], str],
        mapping: Dict[str, str],
    ) -> None:
        self._cond_edges[src] = (router_fn, mapping)

    def compile(self) -> "_CompiledConditionalGraph":
        return _CompiledConditionalGraph(self)


class _CompiledConditionalGraph:
    def __init__(self, builder: ConditionalStateGraph):
        self.builder = builder

    def invoke(self, initial_state: Dict[str, Any]) -> Agent6GraphState:
        state: Dict[str, Any] = dict(initial_state)
        current = self.builder._entry_point
        visited = 0
        max_steps = 64

        while current and current != ConditionalStateGraph.END:
            visited += 1
            if visited > max_steps:
                raise RuntimeError("Agent 06 routing graph exceeded maximum step budget.")
            node_fn = self.builder._nodes[current]
            updates = node_fn(state)  # type: ignore[arg-type]
            if isinstance(updates, dict):
                state.update(updates)

            if current in self.builder._cond_edges:
                router_fn, mapping = self.builder._cond_edges[current]
                branch_key = router_fn(state)  # type: ignore[arg-type]
                current = mapping.get(branch_key, ConditionalStateGraph.END)
            elif current in self.builder._edges:
                current = self.builder._edges[current]
            else:
                current = ConditionalStateGraph.END

        return state  # type: ignore[return-value]


def _route_after_decomposition_detector(state: Agent6GraphState) -> str:
    return "decompose" if state.get("should_decompose") else "skip_decomposition"


def _route_after_fusion_eligibility(state: Agent6GraphState) -> str:
    return "generate_queries" if state.get("should_rag_fusion") else "skip_rag_fusion"


def build_agent6_workflow(nodes: Agent6GraphNodes) -> Any:
    """Constructs and compiles the conditional Agent 06 LangGraph workflow."""
    end_node = _LG_END if HAS_LANGGRAPH else ConditionalStateGraph.END
    graph = _LGStateGraph(Agent6GraphState) if HAS_LANGGRAPH else ConditionalStateGraph(Agent6GraphState)

    graph.add_node("input_validation", nodes.input_validation)
    graph.add_node("context_builder", nodes.context_builder)
    graph.add_node("intent_classification", nodes.intent_classification)
    graph.add_node("domain_classification", nodes.domain_classification)
    graph.add_node("resource_requirement_detection", nodes.resource_requirement_detection)
    graph.add_node("query_type_classification", nodes.query_type_classification)
    graph.add_node("complexity_analysis", nodes.complexity_analysis)
    graph.add_node("decomposition_detector", nodes.decomposition_detector)
    graph.add_node("query_decomposition", nodes.query_decomposition)
    graph.add_node("decomposition_validation", nodes.decomposition_validation)
    graph.add_node("rag_fusion_eligibility", nodes.rag_fusion_eligibility)
    graph.add_node("multi_query_generation", nodes.multi_query_generation)
    graph.add_node("query_generation_validation", nodes.query_generation_validation)
    graph.add_node("metadata_registry_resolution", nodes.metadata_registry_resolution)
    graph.add_node("tool_registry_resolution", nodes.tool_registry_resolution)
    graph.add_node("retrieval_strategy_selection", nodes.retrieval_strategy_selection)
    graph.add_node("confidence_evaluation", nodes.confidence_evaluation)
    graph.add_node("fallback_handler", nodes.fallback_handler)
    graph.add_node("routing_decision", nodes.routing_decision)

    graph.set_entry_point("input_validation")
    graph.add_edge("input_validation", "context_builder")
    graph.add_edge("context_builder", "intent_classification")
    graph.add_edge("intent_classification", "domain_classification")
    graph.add_edge("domain_classification", "resource_requirement_detection")
    graph.add_edge("resource_requirement_detection", "query_type_classification")
    graph.add_edge("query_type_classification", "complexity_analysis")
    graph.add_edge("complexity_analysis", "decomposition_detector")

    graph.add_conditional_edges(
        "decomposition_detector",
        _route_after_decomposition_detector,
        {
            "decompose": "query_decomposition",
            "skip_decomposition": "rag_fusion_eligibility",
        },
    )
    graph.add_edge("query_decomposition", "decomposition_validation")
    graph.add_edge("decomposition_validation", "rag_fusion_eligibility")

    graph.add_conditional_edges(
        "rag_fusion_eligibility",
        _route_after_fusion_eligibility,
        {
            "generate_queries": "multi_query_generation",
            "skip_rag_fusion": "metadata_registry_resolution",
        },
    )
    graph.add_edge("multi_query_generation", "query_generation_validation")
    graph.add_edge("query_generation_validation", "metadata_registry_resolution")

    graph.add_edge("metadata_registry_resolution", "tool_registry_resolution")
    graph.add_edge("tool_registry_resolution", "retrieval_strategy_selection")
    graph.add_edge("retrieval_strategy_selection", "confidence_evaluation")
    graph.add_edge("confidence_evaluation", "fallback_handler")
    graph.add_edge("fallback_handler", "routing_decision")
    graph.add_edge("routing_decision", end_node)

    return graph.compile()
