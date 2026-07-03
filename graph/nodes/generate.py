"""Node 2: Generate — TRD Section 2.2 Node 2, Section 5.2.

Generates an answer based on retrieved document chunks using an LLM.
"""
from __future__ import annotations

from config.settings import settings
from graph.state import GraphState
from llm import client as llm_client
from llm.client import LLMResponse
from observability import tracing
from observability.logger import get_logger
from prompts.generator_prompt import build_generator_prompt

logger = get_logger(__name__)


class GenerationError(Exception):
    """Raised when answer generation fails."""
    pass


def generate_node(state: GraphState) -> GraphState:
    """Generate an answer based on retrieved chunks.
    
    Args:
        state: Current graph state with query and retrieved chunks
        
    Returns:
        Updated graph state with generated draft answer
        
    Raises:
        GenerationError: If generation fails critically
    """
    try:
        query = state["user_query"]
        chunks = state["retrieved_chunks"]
        
        logger.debug(
            "Starting generation",
            extra={
                "fields": {
                    "query_length": len(query),
                    "chunks_count": len(chunks),
                    "model": settings.llm_model_generator,
                }
            },
        )
        
        # Build prompt with context
        prompt = build_generator_prompt(query, chunks)
        
        # Invoke LLM
        client = llm_client.get_llm_client()
        response: LLMResponse = client.invoke(
            prompt,
            model=settings.llm_model_generator,
            temperature=settings.generator_temperature,
            max_tokens=settings.generator_max_tokens,
        )
        
        # Extract and clean answer
        answer = response.content.strip()
        if not answer:
            raise GenerationError("LLM returned empty response")
        
        state["draft_answer"] = answer
        
        # DEBUG: Log answer propagation
        logger.info(
            "generate_node complete - ANSWER PROPAGATION",
            extra={
                "fields": {
                    "phase": "generate",
                    "generation_length": len(answer),
                    "model": settings.llm_model_generator,
                    "draft_answer_length": len(state.get("draft_answer", "")),
                    "draft_answer_preview": state.get("draft_answer", "")[:100],
                }
            },
        )
        
        # Record in trace
        tracing.record_generation(state, answer)
        
        return state
        
    except Exception as exc:
        logger.error(f"Generation failed: {exc}", exc_info=True)
        # Set empty answer on failure to allow graceful degradation
        state["draft_answer"] = ""
        logger.warning("Set draft_answer to empty string due to generation failure")
        return state
