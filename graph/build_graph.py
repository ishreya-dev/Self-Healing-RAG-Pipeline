"""
LangGraph StateGraph assembly for the self-healing RAG pipeline.

Per TRD Section 2.1 (LangGraph State Machine Design) and Section 2.3 (Edge Transitions).
Implements a cyclical, stateful workflow: retrieve -> generate -> critique ->
conditionally loops back to retrieve (via rewrite_query) with guaranteed termination (TRD 7.4).
"""
from __future__ import annotations

from typing import Any, Dict

from langgraph.graph import END, StateGraph

from graph.nodes.critique import critique_node
from graph.nodes.generate import generate_node
from graph.nodes.respond_fallback import respond_fallback_node
from graph.nodes.respond_success import respond_success_node
from graph.nodes.retrieve import retrieve_node
from graph.nodes.rewrite_query import rewrite_query_node
from graph.routing import route_after_critique
from graph.state import GraphState, init_state
from observability.langsmith_integration import maybe_enable_langsmith
from observability.logger import get_logger

logger = get_logger(__name__)


def _critique_route_node(state: GraphState) -> GraphState:
    """Run the critique routing logic as a graph node so state updates persist."""
    route = route_after_critique(state)
    state["route_decision"] = route
    return state


def _critique_route_selector(state: GraphState) -> str:
    """Select the next node after the critique-routing node."""
    return state.get("route_decision", "fallback")


class GraphBuildError(Exception):
    """Raised when graph construction fails."""
    pass


def build_graph() -> StateGraph:
    """Build and compile the LangGraph StateGraph.
    
    Creates the self-healing RAG pipeline with the following flow:
    1. retrieve: Fetch relevant document chunks
    2. generate: Generate answer from retrieved context
    3. critique: Evaluate answer quality
    4. Conditional routing:
       - PASS -> respond_success (terminate)
       - FAIL + retries available -> rewrite_query -> retrieve (loop)
       - FAIL + no retries -> respond_fallback (terminate)
    
    Returns:
        Compiled LangGraph StateGraph
        
    Raises:
        GraphBuildError: If graph construction fails
    """
    try:
        maybe_enable_langsmith()
        
        graph = StateGraph(GraphState)
        
        # Add nodes
        graph.add_node("retrieve", retrieve_node)
        graph.add_node("generate", generate_node)
        graph.add_node("critique", critique_node)
        graph.add_node("critique_route", _critique_route_node)
        graph.add_node("rewrite_query", rewrite_query_node)
        graph.add_node("respond_success", respond_success_node)
        graph.add_node("respond_fallback", respond_fallback_node)
        
        # Set entry point
        graph.set_entry_point("retrieve")
        
        # Define edges
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", "critique")
        
        # Conditional routing after critique
        graph.add_edge("critique", "critique_route")
        graph.add_conditional_edges(
            "critique_route",
            _critique_route_selector,
            {
                "success": "respond_success",
                "retry": "rewrite_query",
                "fallback": "respond_fallback",
            },
        )
        
        graph.add_edge("rewrite_query", "retrieve")
        graph.add_edge("respond_success", END)
        graph.add_edge("respond_fallback", END)
        
        compiled_graph = graph.compile()
        
        logger.info("Built and compiled LangGraph StateGraph")
        return compiled_graph
        
    except Exception as exc:
        logger.error(f"Failed to build graph: {exc}", exc_info=True)
        raise GraphBuildError(f"Failed to build graph: {exc}") from exc


class GraphExecutor:
    """Executor for the self-healing RAG graph.
    
    Manages graph lifecycle and provides a clean interface for query execution.
    """
    
    def __init__(self):
        self._graph = None
    
    def _get_graph(self) -> StateGraph:
        """Get or create the compiled graph.
        
        Returns:
            Compiled LangGraph StateGraph
        """
        if self._graph is None:
            self._graph = build_graph()
        return self._graph
    
    def run_query(
        self,
        user_query: str,
        max_retries: int = 2,
        critic_mode: str = "balanced",
        include_trace: bool = True,
    ) -> Dict[str, Any]:
        """Execute a RAG query with self-healing retry logic.
        
        Args:
            user_query: User's natural language question
            max_retries: Maximum number of retry attempts
            critic_mode: Critique mode ("strict", "balanced", "lenient")
            include_trace: Whether to include execution trace in response
            
        Returns:
            Dictionary containing the API response with answer, status, and metadata
            
        Raises:
            GraphBuildError: If graph execution fails
        """
        try:
            logger.info(
                "Executing RAG query",
                extra={
                    "fields": {
                        "query_length": len(user_query),
                        "max_retries": max_retries,
                        "critic_mode": critic_mode,
                        "include_trace": include_trace,
                    }
                },
            )
            
            state = init_state(
                user_query=user_query,
                max_retries=max_retries,
                critic_mode=critic_mode,
                include_trace=include_trace,
            )
            
            graph = self._get_graph()
            final_state = graph.invoke(state)
            
            # DEBUG: Log final state before extracting response
            logger.info(
                "Graph execution complete - FINAL STATE",
                extra={
                    "fields": {
                        "final_answer_length": len(final_state.get("final_answer", "")),
                        "final_answer_preview": final_state.get("final_answer", "")[:100],
                        "draft_answer_length": len(final_state.get("draft_answer", "")),
                        "api_response_exists": final_state.get("api_response") is not None,
                        "api_response_answer_length": len(final_state.get("api_response", {}).get("answer", "")),
                    }
                },
            )
            
            result = final_state.get("api_response")
            if result is None:
                raise GraphBuildError("Graph execution did not produce api_response")
            
            logger.info(
                "RAG query completed",
                extra={
                    "fields": {
                        "status": result.get("status"),
                        "retry_count": result.get("retry_count"),
                        "answer_length": len(result.get("answer", "")),
                    }
                },
            )
            
            return result
            
        except Exception as exc:
            logger.error(f"Graph execution failed: {exc}", exc_info=True)
            raise GraphBuildError(f"Graph execution failed: {exc}") from exc


# Singleton instance
_graph_executor: GraphExecutor | None = None


def get_graph_executor() -> GraphExecutor:
    """Get the singleton graph executor instance.
    
    Returns:
        GraphExecutor instance
    """
    global _graph_executor
    if _graph_executor is None:
        _graph_executor = GraphExecutor()
    return _graph_executor


def run_query(
    user_query: str,
    max_retries: int = 2,
    critic_mode: str = "balanced",
    include_trace: bool = True,
) -> Dict[str, Any]:
    """Convenience entry point used by the API layer and tests.
    
    Args:
        user_query: User's natural language question
        max_retries: Maximum number of retry attempts
        critic_mode: Critique mode ("strict", "balanced", "lenient")
        include_trace: Whether to include execution trace in response
        
    Returns:
        Dictionary containing the API response
    """
    executor = get_graph_executor()
    return executor.run_query(
        user_query=user_query,
        max_retries=max_retries,
        critic_mode=critic_mode,
        include_trace=include_trace,
    )
