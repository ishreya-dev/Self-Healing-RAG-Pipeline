"""
Ollama LLM provider implementation.

Provides integration with Ollama for local LLM inference.
"""
from __future__ import annotations

import os
from typing import Any, Dict

from llm.exceptions import ProviderError
from llm.provider_interface import LLMRequest, LLMResponse, ProviderMetadata
from llm.providers.base import BaseLLMProvider
from observability.logger import get_logger

logger = get_logger(__name__)


class OllamaProvider(BaseLLMProvider):
    """Ollama API provider implementation.
    
    Uses Ollama's OpenAI-compatible API for local LLM inference.
    Model is configured via settings.OLLAMA_MODEL.
    """
    
    def __init__(self, timeout: int = 30):
        """Initialize Ollama provider.
        
        Args:
            timeout: Request timeout in seconds
        """
        super().__init__(timeout=timeout)
        self._base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    def _create_client(self):
        """Create Ollama client instance.
        
        Returns:
            Ollama client instance
            
        Raises:
            ProviderError: If ollama package is not installed
        """
        try:
            from ollama import Client
            return Client(host=self._base_url, timeout=self._timeout)
        except ImportError as exc:
            raise ProviderError(
                "ollama package is not installed. Install it with: pip install ollama"
            ) from exc
    
    def _generate_impl(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Ollama API.
        
        Args:
            request: LLM request
            
        Returns:
            LLM response
            
        Raises:
            ProviderError: On Ollama API errors
        """
        try:
            from config.settings import settings
            client = self._get_client()
            
            # Use configured model if not specified in request
            model = request.model or settings.OLLAMA_MODEL
            
            # Strip provider prefix if present (e.g., "ollama:model" -> "model")
            if ":" in model:
                model = model.split(":", 1)[1]
            
            # Convert messages to Ollama format
            # Ollama expects a single prompt string or messages array
            if len(request.messages) == 1:
                prompt = request.messages[0]["content"]
            else:
                # Multi-turn conversation
                prompt = "\n".join(
                    f"{msg['role']}: {msg['content']}" for msg in request.messages
                )
            
            # Prepare request parameters
            kwargs = {
                "model": model,
                "prompt": prompt,
                "options": {
                    "temperature": request.temperature,
                    "num_predict": request.max_tokens,
                },
            }
            
            # Add any extra parameters
            kwargs.update(request.extra_params)
            
            # Make API call
            response = client.generate(**kwargs)
            
            # Extract content
            content = response.get("response", "")
            
            # Extract usage information (Ollama provides limited usage info)
            usage = None
            if "prompt_eval_count" in response or "eval_count" in response:
                usage = {
                    "prompt_tokens": response.get("prompt_eval_count", 0),
                    "completion_tokens": response.get("eval_count", 0),
                    "total_tokens": response.get("prompt_eval_count", 0) + response.get("eval_count", 0),
                }
            
            return LLMResponse(
                content=content,
                usage=usage,
                metadata={"ollama_response": response},
            )
            
        except Exception as exc:
            logger.error(f"Ollama API error: {exc}", exc_info=True)
            raise ProviderError(f"Ollama generation failed: {exc}") from exc
    
    def get_metadata(self) -> ProviderMetadata:
        """Get Ollama provider metadata.
        
        Returns:
            ProviderMetadata with Ollama capabilities
        """
        from config.settings import settings
        return ProviderMetadata(
            name="ollama",
            supports_streaming=True,
            supports_json=False,  # Ollama doesn't natively support JSON mode
            supports_tools=False,
            supports_vision=False,
            supports_reasoning=False,
            max_context_length=8192,  # Varies by model, conservative default
            max_output_tokens=4096,  # Conservative default for Ollama models
            models=[settings.OLLAMA_MODEL] if hasattr(settings, "OLLAMA_MODEL") else [],
        )
