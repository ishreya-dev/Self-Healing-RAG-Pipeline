"""
Backward compatibility wrapper for LLM client.

This module maintains the existing API while using the new provider architecture.
Deprecated: Use AIService directly for new code.
"""
from __future__ import annotations

from typing import Optional

from llm.ai_service import AIService, get_ai_service
from llm.provider_interface import LLMResponse


class LLMClient:
    """Backward compatibility wrapper for the new AIService.
    
    This class provides the same interface as the original LLMClient
    but uses the new provider architecture internally.
    """
    
    def __init__(self, timeout: Optional[int] = None):
        """Initialize LLM client wrapper.
        
        Args:
            timeout: Request timeout in seconds (ignored, kept for compatibility)
        """
        self._ai_service = get_ai_service()
    
    def invoke(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
        response_format_json: bool = False,
    ) -> LLMResponse:
        """Invoke an LLM with the given parameters.
        
        Args:
            prompt: The user prompt to send to the LLM
            model: Model identifier (e.g., "gpt-4-turbo", "claude-3-5-sonnet-20240620")
            temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
            max_tokens: Maximum tokens to generate
            response_format_json: If True, request JSON response format
            
        Returns:
            LLMResponse containing the generated text
        """
        return self._ai_service.generate(
            prompt=prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format_json=response_format_json,
        )


# Singleton instance
_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Get the singleton LLM client instance.
    
    Returns:
        LLMClient instance configured with settings from config.settings
    """
    global _client
    if _client is None:
        _client = LLMClient()
    return _client