"""
AI Service layer.

Provides application-facing abstraction for LLM interactions.
LangGraph nodes use this service instead of directly calling providers.
"""
from __future__ import annotations

import time
from typing import Optional

from config.settings import settings
from llm.metrics import get_metrics_collector
from llm.provider_interface import LLMRequest, LLMResponse
from llm.provider_manager import ProviderManager
from llm.provider_registry import ProviderRegistry
from observability.logger import get_logger

logger = get_logger(__name__)


class AIService:
    """Application-facing AI service.
    
    Responsibilities:
    - Request preparation and normalization
    - Response normalization
    - Provider-independent orchestration
    - Metrics collection
    - Future: caching, streaming, batch processing
    
    LangGraph nodes should use this service instead of calling
    ProviderManager directly.
    """
    
    def __init__(
        self,
        provider_manager: Optional[ProviderManager] = None,
        registry: Optional[ProviderRegistry] = None,
    ):
        """Initialize AI service.
        
        Args:
            provider_manager: Provider manager instance (uses global one if not provided)
            registry: Provider registry to build a ProviderManager from, if
                provider_manager is not given directly.
        """
        if provider_manager is None:
            if registry is not None:
                provider_manager = ProviderManager(registry=registry)
            else:
                from llm import get_provider_manager
                provider_manager = get_provider_manager()
        
        self._provider_manager = provider_manager
        self._metrics = get_metrics_collector()
    
    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format_json: bool = False,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response from an LLM.
        
        This is the main entry point for LangGraph nodes.
        
        Args:
            prompt: User prompt string
            model: Model identifier (uses default if not provided)
            temperature: Sampling temperature (uses default if not provided)
            max_tokens: Maximum tokens to generate (uses default if not provided)
            response_format_json: If True, request JSON response format
            **kwargs: Additional provider-specific parameters
            
        Returns:
            LLMResponse with generated content
            
        Raises:
            ProviderError: If all providers fail
        """
        # Use defaults from settings if not provided
        model = model or getattr(settings, "llm_model_generator", "gpt-4-turbo")
        temperature = temperature if temperature is not None else getattr(settings, "generator_temperature", 0.3)
        max_tokens = max_tokens or getattr(settings, "generator_max_tokens", 500)
        
        # Convert single prompt to messages format
        messages = [{"role": "user", "content": prompt}]
        
        # Create standardized request
        request = LLMRequest(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format_json=response_format_json,
            extra_params=kwargs,
        )
        
        logger.debug(
            "AIService.generate called",
            extra={
                "fields": {
                    "model": model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "response_format_json": response_format_json,
                }
            },
        )
        
        # Call provider manager (handles failover)
        start_time = time.time()
        response = self._provider_manager.generate(request)
        latency = time.time() - start_time
        
        # Record metrics
        if response.provider:
            tokens = None
            if response.usage:
                tokens = response.usage.get("total_tokens")
            self._metrics.record_success(response.provider, latency, tokens)
        
        # Enrich response with service metadata
        response.metadata["ai_service_latency"] = round(latency, 3)
        
        logger.debug(
            "AIService.generate completed",
            extra={
                "fields": {
                    "provider": response.provider,
                    "model": response.model,
                    "latency": round(latency, 3),
                    "content_length": len(response.content),
                }
            },
        )
        
        return response
    
    def generate_with_retry(
        self,
        prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format_json: bool = False,
        **kwargs,
    ) -> LLMResponse:
        """Generate with automatic retry on transient errors.
        
        This method provides an additional layer of retry logic
        on top of the provider manager's failover.
        
        Args:
            prompt: User prompt string
            model: Model identifier
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            response_format_json: If True, request JSON response format
            **kwargs: Additional provider-specific parameters
            
        Returns:
            LLMResponse with generated content
            
        Raises:
            ProviderError: If all retries fail
        """
        max_retries = getattr(settings, "max_retries", 2)
        last_error = None
        
        for attempt in range(max_retries + 1):
            try:
                return self.generate(
                    prompt=prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format_json=response_format_json,
                    **kwargs,
                )
            except Exception as exc:
                last_error = exc
                
                if attempt < max_retries:
                    logger.warning(
                        f"Generation attempt {attempt + 1} failed, retrying: {exc}",
                        extra={"fields": {"attempt": attempt + 1, "error": str(exc)}},
                    )
                else:
                    logger.error(
                        f"Generation failed after {max_retries + 1} attempts: {exc}",
                        exc_info=True,
                    )
                    raise
        
        # Should not reach here, but just in case
        raise last_error
    
    def get_metrics(self) -> dict:
        """Get provider metrics.
        
        Returns:
            Dictionary with all provider metrics
        """
        return self._metrics.get_all_metrics()
    
    def reset_metrics(self) -> None:
        """Reset all metrics."""
        self._metrics.reset()
        logger.debug("Reset all provider metrics")


# Global AI service instance
_ai_service: Optional[AIService] = None


def get_ai_service() -> AIService:
    """Get the global AI service instance.
    
    Returns:
        AIService singleton instance
    """
    global _ai_service
    if _ai_service is None:
        _ai_service = AIService()
    return _ai_service