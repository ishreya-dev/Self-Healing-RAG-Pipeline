"""
OpenRouter LLM provider implementation.

Provides integration with OpenRouter's API for accessing multiple LLM models.
"""
from __future__ import annotations

import os
from typing import Any, Dict

from llm.exceptions import ProviderAuthenticationError, ProviderError
from llm.provider_interface import LLMRequest, LLMResponse, ProviderMetadata
from llm.providers.base import BaseLLMProvider
from observability.logger import get_logger

logger = get_logger(__name__)


class OpenRouterProvider(BaseLLMProvider):
    """OpenRouter API provider implementation.
    
    Uses OpenRouter's OpenAI-compatible API to access multiple LLM providers.
    Model is configured via settings.OPENROUTER_MODEL.
    """
    
    def __init__(self, timeout: int = 30):
        """Initialize OpenRouter provider.
        
        Args:
            timeout: Request timeout in seconds
        """
        super().__init__(timeout=timeout)
        self._api_key = os.getenv("OPENROUTER_API_KEY")
        if not self._api_key:
            raise ProviderAuthenticationError(
                "OPENROUTER_API_KEY is not set. Get a free key at "
                "https://openrouter.ai/keys and add it to your .env file."
            )
    
    def _create_client(self):
        """Create OpenRouter client instance.
        
        Returns:
            OpenAI client configured for OpenRouter
            
        Raises:
            ProviderAuthenticationError: If openai package is not installed
        """
        try:
            from openai import OpenAI
            return OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self._api_key,
                default_headers={
                    "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost"),
                    "X-Title": os.getenv("OPENROUTER_APP_NAME", "self-healing-rag"),
                },
                timeout=self._timeout,
            )
        except ImportError as exc:
            raise ProviderAuthenticationError(
                "openai package is not installed. Install it with: pip install openai"
            ) from exc
    
    def _generate_impl(self, request: LLMRequest) -> LLMResponse:
        """Generate response using OpenRouter API.
        
        Args:
            request: LLM request
            
        Returns:
            LLM response
            
        Raises:
            ProviderError: On OpenRouter API errors
        """
        try:
            from config.settings import settings
            client = self._get_client()
            
            # Use configured model if not specified in request
            model = request.model or settings.OPENROUTER_MODEL
            
            # Strip provider prefix if present (e.g., "openrouter:model" -> "model")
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
                metadata={"openrouter_response": response},
            )
            
        except Exception as exc:
            logger.error(f"OpenRouter API error: {exc}", exc_info=True)
            raise ProviderError(f"OpenRouter generation failed: {exc}") from exc
    
    def get_metadata(self) -> ProviderMetadata:
        """Get OpenRouter provider metadata.
        
        Returns:
            ProviderMetadata with OpenRouter capabilities
        """
        from config.settings import settings
        return ProviderMetadata(
            name="openrouter",
            supports_streaming=True,
            supports_json=True,
            supports_tools=True,
            supports_vision=True,
            supports_reasoning=False,
            max_context_length=128000,  # Varies by model, conservative default
            max_output_tokens=8192,  # Varies by model, conservative default
            models=[settings.OPENROUTER_MODEL] if hasattr(settings, "OPENROUTER_MODEL") else [],
        )
