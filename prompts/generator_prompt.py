"""Generator prompt builder, per TRD Section 6.1.

Constructs prompts for the answer generation LLM with retrieved context.
"""
from __future__ import annotations

from typing import List

from graph.state import Chunk
from observability.logger import get_logger

logger = get_logger(__name__)


GENERATOR_SYSTEM_TEMPLATE = (
    "You are a knowledge assistant. Answer the user's question using ONLY "
    "the context provided below. Do not use external knowledge. If the context does "
    "not contain information needed to answer, say so."
)


def format_chunks(chunks: List[Chunk]) -> str:
    """Format retrieved chunks into a context block for the LLM.
    
    Per TRD 6.1 'Format of context block'.
    
    Args:
        chunks: List of document chunks with text and metadata
        
    Returns:
        Formatted context string with chunk numbers and source information
    """
    if not chunks:
        logger.debug("No chunks provided, returning placeholder")
        return "(no context retrieved)"
    
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk["metadata"].get("document_id", "unknown")
        section = chunk["metadata"].get("section", "")
        
        # Build header with source and optional section
        if section:
            header = f"[{i}] (source: {source}, section: {section})"
        else:
            header = f"[{i}] (source: {source})"
        
        lines.append(f"{header}\n{chunk['text']}")
    
    formatted = "\n\n".join(lines)
    logger.debug(f"Formatted {len(chunks)} chunks into context block")
    return formatted


def build_generator_prompt(user_query: str, chunks: List[Chunk]) -> str:
    """Build the complete prompt for answer generation.
    
    Args:
        user_query: User's original question
        chunks: Retrieved document chunks for context
        
    Returns:
        Complete prompt string for the generation LLM
    """
    context = format_chunks(chunks)
    
    prompt = (
        f"System: {GENERATOR_SYSTEM_TEMPLATE}\n\n"
        f"Context:\n{context}\n\n"
        f"User question: {user_query}\n\n"
        f"Answer:"
    )
    
    logger.debug(
        "Built generator prompt",
        extra={
            "fields": {
                "query_length": len(user_query),
                "chunks_count": len(chunks),
                "prompt_length": len(prompt),
            }
        },
    )
    
    return prompt
