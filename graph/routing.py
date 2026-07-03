"""
Conditional routing logic for the self-healing RAG graph.

Per TRD Section 7.3 (Conditional Edge Logic in LangGraph) and Section 7.2 
(Loop Termination Conditions / soft stops). This module provides the "self-healing" 
character and termination guarantees (TRD 7.4):
  1. Every execution path terminates (retry_count is bounded).
  2. Fallback is always reachable once retries are exhausted.
  3. No hanging/undefined states (exhaustive conditional coverage).
"""
from __future__ import annotations

from difflib import SequenceMatcher

from graph.state import GraphState
from prompts.fallback_template import FALLBACK_MESSAGE
from observability.logger import get_logger

logger = get_logger(__name__)


class RoutingError(Exception):
    """Raised when routing logic fails."""
    pass


def _text_similarity(a: str, b: str) -> float:
    """Calculate lexical similarity between two strings.
    
    Lightweight, dependency-free stand-in for cosine similarity on short strings.
    For semantic similarity, swap this with an embedding-based cosine similarity
    (see TRD 7.2 'Soft stops').
    
    Args:
        a: First string to compare
        b: Second string to compare
        
    Returns:
        Similarity score between 0.0 and 1.0
    """
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def should_skip_rewrite(state: GraphState) -> bool:
    """Detect stuck retry loops before spending another cycle.
    
    Per TRD 7.3: checks if the query and retrieved chunks are similar to the
    previous cycle, indicating a loop that won't produce better results.
    
    Args:
        state: Current graph state
        
    Returns:
        True if rewrite should be skipped and fallback should be used
    """
    trace = state.get("trace", [])
    if len(trace) < 2:
        return False
    
    threshold = state.get("query_similarity_threshold_loop_prevention", 0.9)
    
    # Check query similarity
    last_query = trace[-1].get("query_used", "")
    prev_query = trace[-2].get("query_used", "")
    query_similarity = _text_similarity(last_query, prev_query)
    
    if query_similarity > threshold:
        logger.info(
            "Detected query similarity loop",
            extra={
                "fields": {
                    "similarity": query_similarity,
                    "threshold": threshold,
                    "last_query": last_query[:100],
                    "prev_query": prev_query[:100],
                }
            },
        )
        return True
    
    # Check chunk overlap
    last_chunks = set(trace[-1].get("retrieved_chunk_ids", []))
    prev_chunks = set(trace[-2].get("retrieved_chunk_ids", []))
    
    if last_chunks and last_chunks == prev_chunks:
        logger.info(
            "Detected chunk overlap loop",
            extra={
                "fields": {
                    "chunk_count": len(last_chunks),
                    "chunk_ids": list(last_chunks)[:5],
                }
            },
        )
        return True
    
    return False


def route_after_critique(state: GraphState) -> str:
    """Route graph execution after critique node.
    
    Per TRD 7.3: invoked on the 'critique' node's conditional edges.
    Determines whether to succeed, retry with query rewrite, or fallback.
    
    Args:
        state: Current graph state
        
    Returns:
        One of: "success", "retry", "fallback" - matching the edge map
        registered in graph/build_graph.py
        
    Raises:
        RoutingError: If routing logic fails
    """
    try:
        critique_result = state.get("critique_result")
        verdict = critique_result["verdict"] if critique_result else "FAIL"
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)
        
        logger.debug(
            "Routing after critique",
            extra={
                "fields": {
                    "verdict": verdict,
                    "retry_count": retry_count,
                    "max_retries": max_retries,
                }
            },
        )
        
        # SUCCESS: PASS verdict always terminates (TRD 2.4, 7.2 hard stops)
        if verdict == "PASS":
            logger.info("Routing to success")
            return "success"
        
        # RETRY: FAIL + retries available
        if retry_count < max_retries:
            state["retry_count"] = retry_count + 1
            
            if should_skip_rewrite(state):
                logger.warning(
                    "Skipping rewrite due to loop detection, routing to fallback",
                    extra={"fields": {"retry_count": retry_count + 1}},
                )
                state["final_answer"] = FALLBACK_MESSAGE
                return "fallback"
            
            logger.info(
                "Routing to retry",
                extra={"fields": {"new_retry_count": retry_count + 1}},
            )
            return "retry"
        
        # FALLBACK: FAIL + no retries left
        logger.warning(
            "No retries remaining, routing to fallback",
            extra={"fields": {"retry_count": retry_count}},
        )
        state["final_answer"] = FALLBACK_MESSAGE
        return "fallback"
        
    except Exception as exc:
        logger.error(f"Routing failed: {exc}", exc_info=True)
        # Always fallback on routing errors to ensure termination
        state["final_answer"] = FALLBACK_MESSAGE
        return "fallback"
