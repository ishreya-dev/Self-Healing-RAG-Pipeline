"""
Groq LLM provider implementation.

Provides integration with Groq's API for fast LLM inference.
"""
from __future__ import annotations

import os
from typing import Any, Dict

from llm.exceptions import ProviderAuthenticationError, ProviderError
from llm.provider_interface import LLMRequest, LLMResponse, ProviderMetadata
from llm.providers.base import BaseLLMProvider
from observability.logger import get_logger

logger = get_logger(__name__)


class GroqProvider(BaseLLMProvider):
    """Groq API provider implementation.
    
    Uses Groq's OpenAI-compatible API for fast LLM inference.
    Model is configured via settings.GROQ_MODEL.
    """
    
    def __init__(self, timeout: int = 30):
        """Initialize Groq provider.
        
        Args:
            timeout: Request timeout in seconds
        """
        super().__init__(timeout=timeout)
        self._api_key = os.getenv("GROQ_API_KEY")
        if not self._api_key:
            raise ProviderAuthenticationError(
                "GROQ_API_KEY is not set. Get a free key at "
                "https://console.groq.com/keys and add it to your .env file."
            )
    
    def _create_client(self):
        """Create Groq client instance.
        
        Returns:
            Groq client instance
            
        Raises:
            ProviderAuthenticationError: If groq package is not installed
        """
        try:
            from groq import Groq
            return Groq(api_key=self._api_key, timeout=self._timeout)
        except ImportError as exc:
            raise ProviderAuthenticationError(
                "groq package is not installed. Install it with: pip install groq"
            ) from exc
    
    def _generate_impl(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Groq API.
        
        Args:
            request: LLM request
            
        Returns:
            LLM response
            
        Raises:
            ProviderError: On Groq API errors
        """
        try:
            from config.settings import settings
            client = self._get_client()
            
            # Use configured model if not specified in request
            model = request.model or settings.GROQ_MODEL
            
            # Strip provider prefix if present (e.g., "groq:model" -> "model")
            if ":" in model:
                model = model.split(":", 1)[1]
            
            # Prepare request parameters
            kwargs = {
                "model": model,
                "messages": request.messages,
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
            }
            
            # Add JSON format if requested
            if request.response_format_json:
                kwargs["response_format"] = {"type": "json_object"}
            
            # Add any extra parameters
            kwargs.update(request.extra_params)
            
            # Make API call
            response = client.chat.completions.create(**kwargs)
            
            # Extract content
            content = response.choices[0].message.content
            
            # Extract usage information
            usage = None
            if hasattr(response, "usage") and response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            
            return LLMResponse(
                content=content,
                usage=usage,
                metadata={"groq_response": response},
            )
            
        except Exception as exc:
            logger.error(f"Groq API error: {exc}", exc_info=True)
            raise ProviderError(f"Groq generation failed: {exc}") from exc
    
    def get_metadata(self) -> ProviderMetadata:
        """Get Groq provider metadata.
        
        Returns:
            ProviderMetadata with Groq capabilities
        """
        from config.settings import settings
        return ProviderMetadata(
            name="groq",
            supports_streaming=True,
            supports_json=True,
            supports_tools=False,
            supports_vision=False,
            supports_reasoning=False,
            max_context_length=32768,  # Groq supports up to 32k context
            max_output_tokens=8192,  # Groq supports up to 8k output tokens
            models=[settings.GROQ_MODEL] if hasattr(settings, "GROQ_MODEL") else [],
        )
