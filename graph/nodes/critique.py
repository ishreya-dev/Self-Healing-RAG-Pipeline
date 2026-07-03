"""
Node 3: Critique — TRD Section 2.2 Node 3, Section 5.3 (two-stage critic).

Stage 1: optional heuristic pre-filter (cosine similarity short-circuit).
Stage 2: LLM-based critic, forced JSON output, validated and parsed.
JSON parse failure -> treated as FAIL (never silently passes an ungrounded answer).
"""
from __future__ import annotations

import json
from typing import List

import numpy as np

from config.settings import settings
from graph.state import Chunk, CritiqueResult, GraphState
from llm import client as llm_client
from observability import tracing
from observability.logger import get_logger
from prompts.critic_prompt import build_critic_prompt
from retrieval.embeddings import get_embedding_provider

logger = get_logger(__name__)


class CritiqueError(Exception):
    """Raised when critique evaluation fails."""
    pass


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors.
    
    Args:
        a: First vector
        b: Second vector
        
    Returns:
        Cosine similarity score between 0.0 and 1.0
    """
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _heuristic_prefilter(answer: str, chunks: List[Chunk]) -> str:
    """TRD 5.3 Stage 1: heuristic pre-filter using embedding similarity.
    
    Args:
        answer: Generated answer to evaluate
        chunks: Retrieved document chunks
        
    Returns:
        One of: "likely_grounded", "likely_ungrounded", "uncertain"
    """
    if not chunks:
        logger.debug("Heuristic prefilter: no chunks, returning likely_ungrounded")
        return "likely_ungrounded"
    
    try:
        embedder = get_embedding_provider()
        answer_vec = embedder.embed(answer)
        chunk_text = "\n".join(c["text"] for c in chunks)
        chunk_vec = embedder.embed(chunk_text)
        
        similarity = _cosine_similarity(answer_vec, chunk_vec)
        
        logger.debug(
            "Heuristic prefilter completed",
            extra={"fields": {"similarity": similarity}},
        )
        
        if similarity > settings.heuristic_similarity_threshold_high:
            return "likely_grounded"
        if similarity < settings.heuristic_similarity_threshold_low:
            return "likely_ungrounded"
        return "uncertain"
        
    except Exception as exc:
        logger.warning(f"Heuristic prefilter failed: {exc}, returning uncertain")
        return "uncertain"


def _llm_critique(answer: str, chunks: List[Chunk], mode: str) -> CritiqueResult:
    """TRD 5.3 Stage 2: LLM-based critic (primary evaluator).
    
    Args:
        answer: Generated answer to evaluate
        chunks: Retrieved document chunks
        mode: Critique mode ("strict", "balanced", "lenient")
        
    Returns:
        CritiqueResult with verdict, reasoning, and missing information
        
    Raises:
        CritiqueError: If LLM critique fails
    """
    try:
        prompt = build_critic_prompt(answer, chunks, mode)
        client = llm_client.get_llm_client()
        
        logger.debug(
            "Invoking LLM critic",
            extra={
                "fields": {
                    "model": settings.llm_model_critic,
                    "mode": mode,
                    "answer_length": len(answer),
                    "chunks_count": len(chunks),
                }
            },
        )
        
        response = client.invoke(
            prompt,
            model=settings.llm_model_critic,
            temperature=settings.critic_temperature,
            max_tokens=settings.critic_max_tokens,
            response_format_json=True,
        )
        
        # Parse and validate JSON response
        try:
            result = json.loads(response.content)
            verdict = result["verdict"]
            reasoning = result["reasoning"]
            missing_information = result["missing_information"]
            
            # Validate required fields
            if verdict not in ("PASS", "FAIL"):
                raise ValueError(f"Invalid verdict: {verdict}")
            if not isinstance(reasoning, str):
                raise ValueError(f"Invalid reasoning type: {type(reasoning)}")
            if not isinstance(missing_information, list):
                raise ValueError(f"Invalid missing_information type: {type(missing_information)}")
            
            critique_result = CritiqueResult(
                verdict=verdict,
                reasoning=reasoning,
                missing_information=missing_information,
            )
            
            logger.debug(
                "LLM critique completed",
                extra={"fields": {"verdict": verdict}},
            )
            
            return critique_result
            
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as parse_exc:
            logger.warning(f"Critic JSON parse failed: {parse_exc}")
            # JSON parse failure -> treated as FAIL (never silently passes)
            return CritiqueResult(
                verdict="FAIL",
                reasoning="Critic evaluation could not be parsed",
                missing_information=["internal evaluation error"],
            )
            
    except Exception as exc:
        logger.error(f"LLM critique failed: {exc}", exc_info=True)
        raise CritiqueError(f"LLM critique failed: {exc}") from exc


def critique_node(state: GraphState) -> GraphState:
    """Evaluate the quality and grounding of the generated answer.
    
    Per TRD 5.3: two-stage critic with optional heuristic pre-filter.
    
    Args:
        state: Current graph state with draft answer and retrieved chunks
        
    Returns:
        Updated graph state with critique result
    """
    try:
        answer = state["draft_answer"]
        chunks = state["retrieved_chunks"]
        mode = state.get("critic_mode", settings.critic_mode)
        
        logger.debug(
            "Starting critique",
            extra={
                "fields": {
                    "answer_length": len(answer),
                    "chunks_count": len(chunks),
                    "mode": mode,
                }
            },
        )
        
        # Determine if we should use heuristic prefilter
        use_prefilter = settings.heuristic_prefilter_enabled and mode != "strict"
        
        if use_prefilter:
            pf = _heuristic_prefilter(answer, chunks)
            
            # In lenient mode, we can short-circuit based on heuristic
            if mode == "lenient":
                if pf == "likely_grounded":
                    result = CritiqueResult(
                        verdict="PASS",
                        reasoning="Heuristic pre-filter: high similarity",
                        missing_information=[],
                    )
                    logger.info("Critique short-circuited by heuristic (lenient, grounded)")
                elif pf == "likely_ungrounded":
                    result = CritiqueResult(
                        verdict="FAIL",
                        reasoning="Heuristic pre-filter: low similarity",
                        missing_information=["insufficient grounding"],
                    )
                    logger.info("Critique short-circuited by heuristic (lenient, ungrounded)")
                else:
                    # Uncertain -> use LLM critic
                    result = _llm_critique(answer, chunks, mode)
            else:
                # Balanced mode: use heuristic only as a signal, always run LLM critic
                result = _llm_critique(answer, chunks, mode)
        else:
            # No prefilter or strict mode: always use LLM critic
            result = _llm_critique(answer, chunks, mode)
        
        state["critique_result"] = result
        
        # Record in trace
        tracing.record_critique(
            state,
            result["verdict"],
            result["reasoning"],
            result["missing_information"],
        )
        
        logger.info(
            "critique_node complete",
            extra={
                "fields": {
                    "phase": "critique",
                    "verdict": result["verdict"],
                    "reasoning_length": len(result["reasoning"]),
                    "missing_info_count": len(result["missing_information"]),
                }
            },
        )
        
        return state
        
    except Exception as exc:
        logger.error(f"Critique failed: {exc}", exc_info=True)
        # On failure, return FAIL verdict to ensure safety
        state["critique_result"] = CritiqueResult(
            verdict="FAIL",
            reasoning=f"Critique evaluation failed: {exc}",
            missing_information=["evaluation error"],
        )
        logger.warning("Set critique_result to FAIL due to evaluation error")
        return state
