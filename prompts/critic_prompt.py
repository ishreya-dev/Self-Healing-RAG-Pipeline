"""Critic prompt builder, per TRD Section 6.2 (Strict JSON Schema Enforced).

Constructs prompts for the critique LLM with strict JSON output requirements.
"""
from __future__ import annotations

from typing import List

from graph.state import Chunk
from prompts.generator_prompt import format_chunks
from observability.logger import get_logger

logger = get_logger(__name__)


CRITIC_SYSTEM_TEMPLATE = """You are a grounding evaluator. Your task is to determine whether a 
given answer is grounded in the provided context.

An answer is GROUNDED if:
- Every claim in the answer is supported by the context
- No information is inferred beyond what the context states
- The answer does not contradict the context

An answer is NOT GROUNDED if:
- Any significant claim is not supported by the context
- The answer infers conclusions not stated in the context
- The answer misrepresents or contradicts the context"""


STRICTNESS_INSTRUCTIONS = {
    "strict": (
        "Evaluation mode: STRICT. Any unsupported claim, even minor details, should result in FAIL. "
        "Partial grounding is insufficient; require complete support."
    ),
    "balanced": (
        "Evaluation mode: BALANCED. Major claims must be grounded. Minor details not contradicted "
        "may be accepted. If >80% of the answer is grounded, consider PASS."
    ),
    "lenient": (
        "Evaluation mode: LENIENT. Focus on whether the overall message is grounded. Minor ungrounded "
        "claims acceptable if main answer supported. If >60% of the answer is grounded, consider PASS."
    ),
}


RESPONSE_SCHEMA_INSTRUCTION = """Respond ONLY with valid JSON in this exact format (no markdown, no code block):
{
  "verdict": "PASS" or "FAIL",
  "reasoning": "Explanation of your verdict",
  "missing_information": ["specific item 1", "specific item 2"]
}"""


def get_strictness_instruction(mode: str) -> str:
    """Get the strictness instruction for the given critique mode.
    
    Args:
        mode: Critique mode ("strict", "balanced", "lenient")
        
    Returns:
        Strictness instruction string
    """
    return STRICTNESS_INSTRUCTIONS.get(mode, STRICTNESS_INSTRUCTIONS["balanced"])


def build_critic_prompt(answer: str, chunks: List[Chunk], mode: str = "balanced") -> str:
    """Build the complete prompt for answer critique.
    
    Args:
        answer: Generated answer to evaluate
        chunks: Retrieved document chunks for context
        mode: Critique mode ("strict", "balanced", "lenient")
        
    Returns:
        Complete prompt string for the critique LLM
    """
    context = format_chunks(chunks)
    strictness = get_strictness_instruction(mode)
    
    prompt = (
        f"System: {CRITIC_SYSTEM_TEMPLATE}\n\n"
        f"Context:\n{context}\n\n"
        f"Answer to evaluate:\n{answer}\n\n"
        f"{strictness}\n\n"
        f"{RESPONSE_SCHEMA_INSTRUCTION}\n\n"
        f"Response:"
    )
    
    logger.debug(
        "Built critic prompt",
        extra={
            "fields": {
                "answer_length": len(answer),
                "chunks_count": len(chunks),
                "mode": mode,
                "prompt_length": len(prompt),
            }
        },
    )
    
    return prompt
