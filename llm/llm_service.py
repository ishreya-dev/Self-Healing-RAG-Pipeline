"""
LLM Service layer.

Provides application-facing abstraction for LLM interactions.
LangGraph nodes use this service instead of directly calling providers.

This is the preferred API. AIService is deprecated but maintained for backward compatibility.
"""
from __future__ import annotations

import time
from typing import Optional

from config.settings import settings
from llm.exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ProviderValidationError,
)
from llm.metrics import get_metrics_collector
from llm.provider_interface import LLMRequest, LLMResponse
from llm.provider_manager import ProviderManager
from llm.provider_registry import ProviderRegistry
from observability.logger import get_logger

logger = get_logger(__name__)


class LLMService:
    """Application-facing LLM service.
    
    Responsibilities:
    - Request preparation and normalization
    - Response normalization
    - Provider-independent orchestration
    - Metrics collection
    - Future: caching, streaming, batch processing
    
    LangGraph nodes should use this service instead of calling
    ProviderManager directly.
    
    This is the preferred service class. Use get_llm_service() to obtain an instance.
    """
    
    def __init__(
        self,
        provider_manager: Optional[ProviderManager] = None,
        registry: Optional[ProviderRegistry] = None,
    ):
        """Initialize LLM service.
        
        Args:
            provider_manager: Provider manager instance (uses global one if not provided)
            registry: Provider registry to build a ProviderManager from, if
                provider_manager is not given directly. Useful for tests that
                want to inject a registry without constructing a ProviderManager
                themselves.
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
            "LLMService.generate called",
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
        response.metadata["llm_service_latency"] = round(latency, 3)
        
        logger.debug(
            "LLMService.generate completed",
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
                
                # Check if error is retryable
                is_retryable = self._is_retryable_error(exc)
                
                if attempt < max_retries and is_retryable:
                    logger.warning(
                        f"Generation attempt {attempt + 1} failed with retryable error, retrying: {exc}",
                        extra={
                            "fields": {
                                "attempt": attempt + 1,
                                "error": str(exc),
                                "error_type": type(exc).__name__,
                                "retryable": True,
                            }
                        },
                    )
                else:
                    # Non-retryable error or final attempt
                    if not is_retryable:
                        logger.error(
                            f"Generation failed with non-retryable error: {exc}",
                            extra={
                                "fields": {
                                    "attempt": attempt + 1,
                                    "error": str(exc),
                                    "error_type": type(exc).__name__,
                                    "retryable": False,
                                }
                            },
                        )
                    else:
                        logger.error(
                            f"Generation failed after {max_retries + 1} attempts: {exc}",
                            exc_info=True,
                            extra={
                                "fields": {
                                    "attempt": attempt + 1,
                                    "error": str(exc),
                                    "error_type": type(exc).__name__,
                                }
                            },
                        )
                    raise
        
        # Should not reach here, but just in case
        if last_error is not None:
            raise last_error
    
    def _is_retryable_error(self, exc: Exception) -> bool:
        """Determine if an error should be retried.
        
        Args:
            exc: Exception to classify
            
        Returns:
            True if error is retryable
        """
        # Import here to avoid circular dependency
        from llm.exceptions import (
            ProviderAuthenticationError,
            ProviderRateLimitError,
            ProviderResponseError,
            ProviderTimeoutError,
            ProviderUnavailableError,
            ProviderValidationError,
            ProviderError,
        )
        
        # Provider-specific error classification
        if isinstance(exc, ProviderError):
            retryable_errors = (
                ProviderRateLimitError,
                ProviderTimeoutError,
                ProviderUnavailableError,
                ProviderResponseError,
            )
            non_retryable_errors = (
                ProviderAuthenticationError,
                ProviderValidationError,
            )
            
            if isinstance(exc, non_retryable_errors):
                return False
            
            if isinstance(exc, retryable_errors):
                return True
            
            # Unknown ProviderError - retry by default
            return True
        
        # For non-ProviderError exceptions, check error message patterns
        error_str = str(exc).lower()
        
        # Retryable patterns
        if any(pattern in error_str for pattern in ["timeout", "timed out", "rate limit", "429", "quota"]):
            return True
        
        # Non-retryable patterns
        if any(pattern in error_str for pattern in ["unauthorized", "401", "invalid api key", "authentication"]):
            return False
        
        # Default: retry unknown errors
        return True
    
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


# Global LLM service instance
_llm_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    """Get the global LLM service instance.
    
    This is the preferred way to access the LLM service.
    
    Returns:
        LLMService singleton instance
    """
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service


# Backward compatibility alias
# Deprecated: Use get_llm_service() instead
class AIService(LLMService):
    """Deprecated: Use LLMService instead.
    
    This class is maintained for backward compatibility.
    New code should use LLMService and get_llm_service().
    """
    pass


def get_ai_service() -> LLMService:
    """Get the global AI service instance.
    
    .. deprecated::
        Use :func:`get_llm_service` instead.
        This function is maintained for backward compatibility.
    
    Returns:
        LLMService singleton instance
    """
    import warnings
    warnings.warn(
        "get_ai_service() is deprecated. Use get_llm_service() instead.",
        DeprecationWarning,
        stacklevel=2
    )
    return get_llm_service()