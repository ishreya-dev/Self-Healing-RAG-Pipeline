"""
Per-cycle trace management for observability.

Per TRD Section 4.4 (Trace Structure Definition) and Section 10.2 (Trace Structure Usage).
Provides functions to record execution traces throughout the RAG pipeline.
"""
from __future__ import annotations

from typing import List

from graph.state import GraphState, TraceEntry, new_trace_entry
from observability.logger import get_logger

logger = get_logger(__name__)


class TracingError(Exception):
    """Raised when tracing operations fail."""
    pass


def start_cycle(state: GraphState, query_used: str) -> None:
    """Start a new execution cycle in the trace.
    
    Called at the top of the retrieve node for each new cycle.
    
    Args:
        state: Current graph state
        query_used: Query text used in this cycle
        
    Raises:
        TracingError: If trace cannot be started
    """
    try:
        cycle_number = len(state.get("trace", [])) + 1
        trace_entry: TraceEntry = new_trace_entry(cycle_number, query_used)
        
        if "trace" not in state:
            state["trace"] = []
        
        state["trace"].append(trace_entry)
        
        logger.debug(
            "Started new trace cycle",
            extra={"fields": {"cycle": cycle_number, "query_length": len(query_used)}},
        )
        
    except Exception as exc:
        logger.error(f"Failed to start trace cycle: {exc}", exc_info=True)
        raise TracingError(f"Failed to start trace cycle: {exc}") from exc


def record_retrieval(state: GraphState, chunk_ids: List[str]) -> None:
    """Record retrieval results in the current trace cycle.
    
    Args:
        state: Current graph state
        chunk_ids: List of retrieved chunk IDs
        
    Raises:
        TracingError: If trace cannot be updated
    """
    try:
        trace = state.get("trace", [])
        if not trace:
            logger.warning("No active trace cycle to record retrieval")
            return
        
        current_entry = trace[-1]
        current_entry["retrieved_chunk_ids"] = chunk_ids
        current_entry["retrieved_count"] = len(chunk_ids)
        
        logger.debug(
            "Recorded retrieval in trace",
            extra={"fields": {"chunks_count": len(chunk_ids)}},
        )
        
    except Exception as exc:
        logger.error(f"Failed to record retrieval: {exc}", exc_info=True)
        raise TracingError(f"Failed to record retrieval: {exc}") from exc


def record_generation(state: GraphState, answer: str) -> None:
    """Record generation results in the current trace cycle.
    
    Args:
        state: Current graph state
        answer: Generated answer text
        
    Raises:
        TracingError: If trace cannot be updated
    """
    try:
        trace = state.get("trace", [])
        if not trace:
            logger.warning("No active trace cycle to record generation")
            return
        
        current_entry = trace[-1]
        current_entry["generation_length"] = len(answer)
        
        logger.debug(
            "Recorded generation in trace",
            extra={"fields": {"generation_length": len(answer)}},
        )
        
    except Exception as exc:
        logger.error(f"Failed to record generation: {exc}", exc_info=True)
        raise TracingError(f"Failed to record generation: {exc}") from exc


def record_critique(
    state: GraphState,
    verdict: str,
    reasoning: str,
    missing_information: List[str],
) -> None:
    """Record critique results in the current trace cycle.
    
    Args:
        state: Current graph state
        verdict: Critique verdict ("PASS" or "FAIL")
        reasoning: Critique reasoning text
        missing_information: List of missing information items
        
    Raises:
        TracingError: If trace cannot be updated
    """
    try:
        trace = state.get("trace", [])
        if not trace:
            logger.warning("No active trace cycle to record critique")
            return
        
        current_entry = trace[-1]
        current_entry["critique_verdict"] = verdict
        current_entry["critique_reasoning"] = reasoning
        current_entry["missing_information"] = missing_information
        
        logger.debug(
            "Recorded critique in trace",
            extra={"fields": {"verdict": verdict}},
        )
        
    except Exception as exc:
        logger.error(f"Failed to record critique: {exc}", exc_info=True)
        raise TracingError(f"Failed to record critique: {exc}") from exc
