"""Node 1: Retrieve — TRD Section 2.2 Node 1, Section 5.1.

Retrieves relevant document chunks using FAISS similarity search.
"""
from __future__ import annotations

from typing import List

from config.settings import settings
from graph.state import Chunk, GraphState
from observability import tracing
from observability.logger import get_logger
from retrieval.faiss_index import faiss_lookup

logger = get_logger(__name__)


class RetrievalError(Exception):
    """Raised when document retrieval fails."""
    pass


def retrieve_node(state: GraphState) -> GraphState:
    """Retrieve relevant document chunks for the query.
    
    Args:
        state: Current graph state containing the query
        
    Returns:
        Updated graph state with retrieved chunks
        
    Raises:
        RetrievalError: If retrieval fails critically
    """
    try:
        # Use rewritten query if available, otherwise fall back to original query
        query: str = state.get("rewritten_query") or state["user_query"]
        
        logger.debug(
            "Starting retrieval",
            extra={"fields": {"query_length": len(query), "top_k": settings.top_k}},
        )
        
        # Start tracing cycle
        tracing.start_cycle(state, query_used=query)
        
        # Perform FAISS lookup
        chunks: List[Chunk] = faiss_lookup(query, top_k=settings.top_k)
        state["retrieved_chunks"] = chunks
        
        # Record retrieval in trace
        chunk_ids = [c["id"] for c in chunks]
        tracing.record_retrieval(state, chunk_ids=chunk_ids)
        
        logger.info(
            "retrieve_node complete",
            extra={
                "fields": {
                    "phase": "retrieve",
                    "query": query[:200],  # Truncate for logging
                    "retrieved_count": len(chunks),
                    "chunk_ids": chunk_ids[:5],  # Log first 5 IDs
                }
            },
        )
        
        return state
        
    except Exception as exc:
        logger.error(f"Retrieval failed: {exc}", exc_info=True)
        # Set empty chunks on failure to allow graceful degradation
        state["retrieved_chunks"] = []
        logger.warning("Set retrieved_chunks to empty list due to retrieval failure")
        return state
