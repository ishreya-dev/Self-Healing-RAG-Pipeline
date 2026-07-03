"""Query rewriter prompt builder, per TRD Section 6.3.

Constructs prompts for query rewriting based on critique feedback.
"""
from __future__ import annotations

from typing import List

from observability.logger import get_logger

logger = get_logger(__name__)


REWRITER_SYSTEM_TEMPLATE = (
    "You are a query refinement expert. Your task is to improve a search "
    "query based on missing information identified by a previous evaluation."
)

REWRITER_INSTRUCTIONS = """Instructions:
1. Preserve the original intent and core question
2. Add specificity by incorporating missing information
3. Clarify any ambiguous terms
4. Output a single natural language question
5. Keep the query concise (under 20 words)"""


def build_rewriter_prompt(user_query: str, missing_information: List[str]) -> str:
    """Build the complete prompt for query rewriting.
    
    Args:
        user_query: Original user query to refine
        missing_information: List of missing information from critique
        
    Returns:
        Complete prompt string for the rewriter LLM
    """
    # Format missing information as bullet points
    if missing_information:
        missing_block = "\n".join(f"- {item}" for item in missing_information)
    else:
        missing_block = "- (none specified)"
        logger.debug("No missing information provided for query rewrite")
    
    prompt = (
        f"System: {REWRITER_SYSTEM_TEMPLATE}\n\n"
        f"Original query:\n{user_query}\n\n"
        f"Missing information from previous search:\n{missing_block}\n\n"
        f"{REWRITER_INSTRUCTIONS}\n\n"
        f"Refined query:"
    )
    
    logger.debug(
        "Built rewriter prompt",
        extra={
            "fields": {
                "query_length": len(user_query),
                "missing_info_count": len(missing_information),
                "prompt_length": len(prompt),
            }
        },
    )
    
    return prompt
