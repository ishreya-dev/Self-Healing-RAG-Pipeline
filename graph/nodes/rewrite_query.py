"""Node 4: Rewrite Query — TRD Section 2.2 Node 4, Section 5.4.

Rewrites the user query based on critique feedback to improve retrieval.
retry_count is NOT incremented here (TRD 4.3): it is incremented in the
routing logic before this node is entered.
"""
from __future__ import annotations

from config.settings import settings
from graph.state import GraphState
from llm import client as llm_client
from llm.client import LLMResponse
from observability.logger import get_logger
from prompts.rewriter_prompt import build_rewriter_prompt

logger = get_logger(__name__)


class QueryRewriteError(Exception):
    """Raised when query rewriting fails."""
    pass


def rewrite_query_node(state: GraphState) -> GraphState:
    """Rewrite the query based on critique feedback.
    
    Args:
        state: Current graph state with critique result
        
    Returns:
        Updated graph state with rewritten query
        
    Note:
        On failure, falls back to original query (TRD 5.4 failure behavior).
        retry_count is NOT incremented here (TRD 4.3).
    """
    try:
        # Extract missing information from critique
        missing_info = []
        if state.get("critique_result"):
            missing_info = state["critique_result"].get("missing_information", [])
        
        original_query = state["user_query"]
        
        logger.debug(
            "Starting query rewrite",
            extra={
                "fields": {
                    "original_query_length": len(original_query),
                    "missing_info_count": len(missing_info),
                    "model": settings.llm_model_rewriter,
                }
            },
        )
        
        # Build rewrite prompt
        prompt = build_rewriter_prompt(original_query, missing_info)
        
        # Invoke LLM for rewrite
        client = llm_client.get_llm_client()
        response: LLMResponse = client.invoke(
            prompt,
            model=settings.llm_model_rewriter,
            temperature=settings.rewriter_temperature,
            max_tokens=settings.rewriter_max_tokens,
        )
        
        # Extract and validate rewritten query
        new_query = response.content.strip()
        if not new_query:
            raise QueryRewriteError("LLM returned empty rewrite")
        
        state["rewritten_query"] = new_query
        
        logger.info(
            "rewrite_query_node complete",
            extra={
                "fields": {
                    "phase": "rewrite_query",
                    "original_query": original_query[:100],
                    "new_query": new_query[:100],
                    "query_length_change": len(new_query) - len(original_query),
                }
            },
        )
        
        return state
        
    except Exception as exc:
        # TRD 5.4 failure behavior: fall back to original query on any rewrite failure
        logger.warning(
            f"Rewriter failed, falling back to original query: {exc}",
            extra={"fields": {"error": str(exc)}},
        )
        state["rewritten_query"] = state["user_query"]
        logger.info("Fell back to original query")
        return state
