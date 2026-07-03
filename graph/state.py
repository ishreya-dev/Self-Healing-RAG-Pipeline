"""
Graph state definitions for the self-healing RAG pipeline.

Per TRD Section 4.1 (Full GraphState Schema) and Section 4.2 (Field Ownership).
Defines the state structure that flows through the LangGraph StateGraph.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TypedDict

from observability.logger import get_logger

logger = get_logger(__name__)


class Chunk(TypedDict):
    """Document chunk with text and metadata."""
    id: str
    text: str
    metadata: Dict[str, Any]


class CritiqueResult(TypedDict):
    """Result of critique evaluation."""
    verdict: str  # "PASS" or "FAIL"
    reasoning: str
    missing_information: List[str]


class TraceEntry(TypedDict):
    """Single execution trace entry for observability."""
    cycle: int
    query_used: str
    retrieved_chunk_ids: List[str]
    retrieved_count: int
    generation_length: int
    critique_verdict: Optional[str]
    critique_reasoning: Optional[str]
    missing_information: Optional[List[str]]
    timestamp: str


class GraphState(TypedDict):
    """State schema for the self-healing RAG graph.
    
    Per TRD Section 4.1, user_query is immutable after initialization.
    All other fields are owned by specific nodes as documented in TRD 4.2.
    """
    # Input (immutable after init)
    user_query: str
    
    # Mutable state (overwritten per cycle)
    rewritten_query: str
    retrieved_chunks: List[Chunk]
    draft_answer: str
    critique_result: Optional[CritiqueResult]
    
    # Control flow
    retry_count: int
    max_retries: int
    critic_mode: str
    
    # Output
    final_answer: str
    route_decision: Optional[str]
    
    # Observability
    trace: List[TraceEntry]
    include_trace: bool
    
    # Final API response payload, set by respond_success_node / respond_fallback_node
    api_response: Optional[Dict[str, Any]]


def init_state(
    user_query: str,
    max_retries: int = 2,
    critic_mode: str = "balanced",
    include_trace: bool = True,
) -> GraphState:
    """Factory for a fresh GraphState at request start.
    
    Per TRD Section 3.1 (Initialization phase).
    
    Args:
        user_query: User's natural language question (immutable)
        max_retries: Maximum number of retry attempts
        critic_mode: Critique mode ("strict", "balanced", "lenient")
        include_trace: Whether to include execution trace in response
        
    Returns:
        Initialized GraphState with default values
    """
    logger.debug(
        "Initializing graph state",
        extra={
            "fields": {
                "query_length": len(user_query),
                "max_retries": max_retries,
                "critic_mode": critic_mode,
                "include_trace": include_trace,
            }
        },
    )
    
    return GraphState(
        user_query=user_query,
        rewritten_query=user_query,
        retrieved_chunks=[],
        draft_answer="",
        critique_result=None,
        retry_count=0,
        max_retries=max_retries,
        critic_mode=critic_mode,
        final_answer="",
        route_decision=None,
        trace=[],
        include_trace=include_trace,
        api_response=None,
    )


def new_trace_entry(cycle: int, query_used: str) -> TraceEntry:
    """Create a new trace entry for observability.
    
    Args:
        cycle: Current retry cycle number
        query_used: Query text used in this cycle
        
    Returns:
        New TraceEntry with default values
    """
    return TraceEntry(
        cycle=cycle,
        query_used=query_used,
        retrieved_chunk_ids=[],
        retrieved_count=0,
        generation_length=0,
        critique_verdict=None,
        critique_reasoning=None,
        missing_information=None,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
    )
