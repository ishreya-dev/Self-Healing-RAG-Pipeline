"""Node 6: Respond Fallback — TRD Section 2.2 Node 6, Section 5.5, Section 6.4.

TRD 3.3 NO PARTIAL ANSWERS: even if an earlier cycle passed critique before a
later regression, this node never resurrects a prior passing answer — it always
returns the honest fallback message.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from graph.state import GraphState
from observability.logger import get_logger
from prompts.fallback_template import FALLBACK_MESSAGE

logger = get_logger(__name__)


class FallbackResponseError(Exception):
    """Raised when fallback response construction fails."""
    pass


def respond_fallback_node(state: GraphState) -> GraphState:
    """Construct the final API response for a failed query.
    
    Per TRD 3.3: NO PARTIAL ANSWERS - always returns the honest fallback message,
    never resurrecting a prior passing answer.
    
    Args:
        state: Current graph state with final answer and trace
        
    Returns:
        Updated graph state with fallback api_response populated
        
    Raises:
        FallbackResponseError: If response construction fails
    """
    try:
        retry_count = state.get("retry_count", 0)
        trace = state.get("trace", [])
        include_trace = state.get("include_trace", False)
        critique_result = state.get("critique_result")
        
        # Extract final verdict from critique if available
        final_verdict: Optional[str] = None
        if critique_result:
            final_verdict = critique_result.get("verdict")
        
        logger.warning(
            "Responding with fallback message",
            extra={
                "fields": {
                    "phase": "respond_fallback",
                    "retry_count": retry_count,
                    "final_verdict": final_verdict,
                    "trace_cycles": len(trace),
                }
            },
        )
        
        # Build metadata
        metadata: Dict[str, Any] = {
            "reason": "max_retries_exceeded",
            "final_verdict": final_verdict,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        }
        
        # Construct API response with fallback message
        state["api_response"] = {
            "answer": FALLBACK_MESSAGE,
            "status": "FALLBACK",
            "retry_count": retry_count,
            "trace": trace if include_trace else None,
            "metadata": metadata,
        }
        
        logger.info("respond_fallback_node complete")
        
        return state
        
    except Exception as exc:
        logger.error(f"Failed to construct fallback response: {exc}", exc_info=True)
        raise FallbackResponseError(f"Failed to construct fallback response: {exc}") from exc
