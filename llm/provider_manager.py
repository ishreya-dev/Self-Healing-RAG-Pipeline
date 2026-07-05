"""
LLM Provider manager with failover logic.

Handles provider selection, failover, and error classification.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from config.settings import settings
from llm.exceptions import (
    NoAvailableProviderError,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ProviderValidationError,
)
from llm.metrics import get_metrics_collector
from llm.provider_interface import LLMProvider, LLMRequest, LLMResponse
from llm.provider_registry import ProviderRegistry
from observability.logger import get_logger

logger = get_logger(__name__)


class ProviderManager:
    """Manages LLM providers with automatic failover.
    
    Responsibilities:
    - Provider selection based on priority list
    - Automatic failover on retryable errors
    - Error classification (retryable vs non-retryable)
    - Structured logging for provider switching
    """
    
    def __init__(self, registry: Optional[ProviderRegistry] = None):
        """Initialize provider manager.
        
        Args:
            registry: Provider registry instance (creates new one if not provided)
        """
        self._registry = registry or ProviderRegistry()
        self._priority_list = self._load_priority_list()
        self._metrics = get_metrics_collector()
    
    def _load_priority_list(self) -> List[str]:
        """Load provider priority list from configuration.
        
        Returns:
            List of provider names in priority order
        """
        priority_str = getattr(settings, "LLM_PRIORITY", "groq,ollama,openrouter")
        priority_list = [p.strip().lower() for p in priority_str.split(",")]
        
        logger.info(
            f"Loaded LLM priority list: {priority_list}",
            extra={"fields": {"priority_list": priority_list}},
        )
        
        return priority_list
    
    def _is_retryable_error(self, exc: ProviderError) -> bool:
        """Determine if an error should trigger failover.
        
        Args:
            exc: Provider error to classify
            
        Returns:
            True if error is retryable and should trigger failover
        """
        # These errors should trigger failover
        retryable_errors = (
            ProviderRateLimitError,
            ProviderTimeoutError,
            ProviderUnavailableError,
            ProviderResponseError,
        )
        
        # These errors should NOT trigger failover
        non_retryable_errors = (
            ProviderAuthenticationError,
            ProviderValidationError,
        )
        
        if isinstance(exc, non_retryable_errors):
            return False
        
        if isinstance(exc, retryable_errors):
            return True
        
        # Default: retry unknown errors
        return True
    
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response with automatic failover.
        
        Tries providers in priority order, failing over on retryable errors.
        
        Args:
            request: LLM request
            
        Returns:
            LLMResponse from the first successful provider
            
        Raises:
            NoAvailableProviderError: If all providers fail
        """
        available = self._registry.available_providers()
        
        # Filter priority list to only include available providers
        providers_to_try = [p for p in self._priority_list if p in available]
        
        if not providers_to_try:
            raise NoAvailableProviderError(
                f"No providers available. Registered: {available}, "
                f"Priority: {self._priority_list}"
            )
        
        logger.info(
            f"Starting generation with provider priority: {providers_to_try}",
            extra={
                "fields": {
                    "providers_to_try": providers_to_try,
                    "model": request.model,
                }
            },
        )
        
        last_error = None
        
        for provider_name in providers_to_try:
            try:
                provider = self._registry.get(provider_name)
                
                logger.info(
                    f"Trying provider: {provider_name}",
                    extra={"fields": {"provider": provider_name, "model": request.model}},
                )
                
                start_time = time.time()
                response = provider.generate(request)
                latency = time.time() - start_time
                
                logger.info(
                    f"Provider succeeded: {provider_name}",
                    extra={
                        "fields": {
                            "provider": provider_name,
                            "model": request.model,
                            "latency_seconds": round(latency, 3),
                            "content_length": len(response.content),
                        }
                    },
                )
                
                # Record success metrics
                tokens = None
                if response.usage:
                    tokens = response.usage.get("total_tokens")
                self._metrics.record_success(provider_name, latency, tokens)
                
                return response
                
            except ProviderError as exc:
                last_error = exc
                
                # Record failure metrics
                self._metrics.record_failure(provider_name)
                
                # Log the error with appropriate severity
                if self._is_retryable_error(exc):
                    logger.warning(
                        f"Provider {provider_name} failed with retryable error: {exc}",
                        extra={
                            "fields": {
                                "provider": provider_name,
                                "error_type": type(exc).__name__,
                                "error_message": str(exc),
                                "retryable": True,
                            }
                        },
                    )
                else:
                    # Non-retryable error (e.g., auth, validation)
                    # Log as warning but continue to next provider
                    # Authentication failure for one provider must NOT prevent trying others
                    logger.warning(
                        f"Provider {provider_name} failed with non-retryable error: {exc}",
                        extra={
                            "fields": {
                                "provider": provider_name,
                                "error_type": type(exc).__name__,
                                "error_message": str(exc),
                                "retryable": False,
                            }
                        },
                    )
                # Continue to next provider regardless of error type
                continue
            
            except Exception as exc:
                last_error = exc
                self._metrics.record_failure(provider_name)
                logger.error(
                    f"Provider {provider_name} failed with unexpected error: {exc}",
                    exc_info=True,
                    extra={
                        "fields": {
                            "provider": provider_name,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc),
                        }
                    },
                )
                continue
        
        # All providers failed
        error_msg = f"All providers failed. Last error: {last_error}"
        logger.error(error_msg, extra={"fields": {"providers_tried": providers_to_try}})
        raise NoAvailableProviderError(error_msg) from last_error
    
    def _ordered_providers(self) -> List[Tuple[str, LLMProvider]]:
        """Get all registered providers ordered by metadata.priority ascending
        (lower priority number = tried first).
        
        Returns:
            List of (name, provider) tuples in priority order
        """
        all_metadata = self._registry.get_all_metadata()
        names = self._registry.available_providers()
        
        def _priority_of(name: str) -> int:
            metadata = all_metadata.get(name)
            return getattr(metadata, "priority", 0) if metadata is not None else 0
        
        ordered_names = sorted(names, key=_priority_of)
        return [(name, self._registry.get(name)) for name in ordered_names]
    
    def get_client(self, name: Optional[str] = None):
        """Get a live provider client.
        
        If `name` is given, gets a client from that specific provider and lets
        any error propagate directly (no failover). If `name` is omitted,
        tries all registered providers in priority order (ascending
        metadata.priority) and returns the first client that succeeds.
        
        Args:
            name: Specific provider name, or None to try all providers in
                priority order
        
        Returns:
            Provider client instance
        
        Raises:
            NoAvailableProviderError: If the named provider isn't registered,
                or (when name is None) if every provider fails
            Exception: Whatever error the named provider's get_client() raises,
                when name is given
        """
        if name is not None:
            provider = self._registry.get(name)
            if provider is None:
                raise NoAvailableProviderError(
                    f"Provider '{name}' is not registered. "
                    f"Available providers: {self._registry.available_providers()}"
                )
            return provider.get_client()
        
        last_error = None
        for provider_name, provider in self._ordered_providers():
            try:
                logger.info(
                    f"Trying to get client from provider: {provider_name}",
                    extra={"fields": {"provider": provider_name}},
                )
                client = provider.get_client()
                self._metrics.record_success(provider_name, 0.0)
                return client
            except Exception as exc:
                last_error = exc
                self._metrics.record_failure(provider_name)
                logger.warning(
                    f"Provider {provider_name} failed to produce a client: {exc}",
                    extra={"fields": {"provider": provider_name, "error": str(exc)}},
                )
                continue
        
        error_msg = f"All providers failed to produce a client. Last error: {last_error}"
        logger.error(error_msg)
        raise NoAvailableProviderError(error_msg) from last_error
    
    def get_metrics(self) -> Dict[str, Dict]:
        """Get metrics for all providers tracked by this manager.
        
        Returns:
            Dictionary mapping provider names to their metrics
        """
        return self._metrics.get_all_metrics()
    
    def register_provider(self, provider: LLMProvider) -> None:
        """Register a provider with the manager.
        
        Args:
            provider: Provider instance to register
        """
        self._registry.register(provider)
    
    def get_registry(self) -> ProviderRegistry:
        """Get the provider registry.
        
        Returns:
            ProviderRegistry instance
        """
        return self._registry
    
    def get_available_providers(self) -> List[str]:
        """Get list of available providers.
        
        Returns:
            List of provider names
        """
        return self._registry.available_providers()