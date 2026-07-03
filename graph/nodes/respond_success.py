"""Node 5: Respond Success — TRD Section 2.2 Node 5, Section 5.5.

Constructs the final API response for a successful, grounded answer.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from graph.state import Chunk, GraphState
from observability.logger import get_logger

logger = get_logger(__name__)


class ResponseError(Exception):
    """Raised when response construction fails."""
    pass


def respond_success_node(state: GraphState) -> GraphState:
    """Construct the final API response for a successful query.
    
    Args:
        state: Current graph state with final answer and trace
        
    Returns:
        Updated graph state with api_response populated
        
    Raises:
        ResponseError: If response construction fails
    """
    try:
        # Get final_answer, fallback to draft_answer if not set
        # (routing function should not modify state in LangGraph)
        final_answer = state.get("final_answer", "") or state.get("draft_answer", "")
        retry_count = state.get("retry_count", 0)
        retrieved_chunks = state.get("retrieved_chunks", [])
        trace = state.get("trace", [])
        include_trace = state.get("include_trace", False)
        
        # DEBUG: Log answer propagation
        logger.info(
            "respond_success_node - ANSWER PROPAGATION",
            extra={
                "fields": {
                    "phase": "respond_success",
                    "final_answer_length": len(final_answer),
                    "final_answer_preview": final_answer[:100],
                    "retry_count": retry_count,
                    "chunks_used_count": len(retrieved_chunks),
                    "trace_included": include_trace,
                    "trace_entries": len(trace),
                }
            },
        )
        
        # Build metadata
        chunks_used = [c["id"] for c in retrieved_chunks]
        metadata: Dict[str, Any] = {
            "chunks_used": chunks_used,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        }
        
        # Construct API response
        state["api_response"] = {
            "answer": final_answer,
            "status": "GROUNDED",
            "retry_count": retry_count,
            "trace": trace if include_trace else None,
            "metadata": metadata,
        }
        
        logger.info(
            "respond_success_node complete",
            extra={
                "fields": {
                    "phase": "respond_success",
                    "answer_length": len(final_answer),
                    "retry_count": retry_count,
                    "chunks_used_count": len(chunks_used),
                    "trace_included": include_trace,
                }
            },
        )
        
        return state
        
    except Exception as exc:
        logger.error(f"Failed to construct success response: {exc}", exc_info=True)
        raise ResponseError(f"Failed to construct success response: {exc}") from exc
