"""
Base LLM provider implementation.

Provides common functionality for all LLM providers including
client reuse, error handling, and standard operations.
"""
from __future__ import annotations

import os
from abc import abstractmethod
from typing import Any, Dict, Optional

from llm.exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ProviderValidationError,
)
from llm.provider_interface import LLMProvider, LLMRequest, LLMResponse, ProviderMetadata
from observability.logger import get_logger

logger = get_logger(__name__)


class BaseLLMProvider(LLMProvider):
    """Base implementation of LLMProvider with common functionality.
    
    Provides:
    - Client reuse via lazy initialization
    - Standard error handling and mapping
    - Common utility methods
    
    Subclasses must implement:
    - _create_client() - Create provider-specific client
    - _generate_impl(request) - Provider-specific generation logic
    - get_metadata() - Return provider metadata
    """
    
    def __init__(self, timeout: int = 30):
        """Initialize base provider.
        
        Args:
            timeout: Request timeout in seconds
        """
        super().__init__()
        self._timeout = timeout
        self._client = None
    
    def _get_client(self):
        """Get or create client instance (singleton pattern).
        
        Returns:
            Provider client instance
        """
        if self._client is None:
            self._client = self._create_client()
            logger.debug(f"Created new client for {self.__class__.__name__}")
        return self._client
    
    @abstractmethod
    def _create_client(self):
        """Create provider-specific client instance.
        
        Returns:
            New client instance
        """
        pass
    
    @abstractmethod
    def _generate_impl(self, request: LLMRequest) -> LLMResponse:
        """Provider-specific generation implementation.
        
        Args:
            request: LLM request
            
        Returns:
            LLM response
            
        Raises:
            ProviderError: On provider-specific errors
        """
        pass
    
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response from LLM with error handling.
        
        Args:
            request: Standardized LLM request
            
        Returns:
            LLMResponse with generated content
            
        Raises:
            ProviderError: On provider-specific errors
        """
        try:
            logger.debug(
                f"Generating with {self.__class__.__name__}",
                extra={
                    "fields": {
                        "provider": self.__class__.__name__,
                        "model": request.model,
                        "temperature": request.temperature,
                        "max_tokens": request.max_tokens,
                    }
                },
            )
            
            response = self._generate_impl(request)
            
            # Enrich response with metadata
            response.model = request.model
            response.provider = self.__class__.__name__
            
            logger.debug(
                f"Generation successful with {self.__class__.__name__}",
                extra={
                    "fields": {
                        "provider": self.__class__.__name__,
                        "model": request.model,
                        "content_length": len(response.content),
                    }
                },
            )
            
            return response
            
        except Exception as exc:
            self._handle_error(exc)
    
    def _handle_error(self, exc: Exception) -> None:
        """Map provider-specific exceptions to custom exceptions.
        
        Args:
            exc: Original exception
            
        Raises:
            ProviderError: Mapped custom exception
        """
        error_str = str(exc).lower()
        error_type = type(exc).__name__
        
        logger.error(
            f"Provider error: {error_type}: {exc}",
            exc_info=True,
            extra={
                "fields": {
                    "provider": self.__class__.__name__,
                    "error_type": error_type,
                    "error_message": str(exc),
                }
            },
        )
        
        # Map common error patterns to custom exceptions
        if any(pattern in error_str for pattern in ["rate limit", "429", "quota"]):
            raise ProviderRateLimitError(f"Rate limit exceeded: {exc}") from exc
        
        if any(pattern in error_str for pattern in ["timeout", "timed out"]):
            raise ProviderTimeoutError(f"Request timeout: {exc}") from exc
        
        if any(pattern in error_str for pattern in ["unauthorized", "401", "invalid api key", "authentication"]):
            raise ProviderAuthenticationError(f"Authentication failed: {exc}") from exc
        
        if any(pattern in error_str for pattern in ["connection", "connect", "unreachable", "network"]):
            raise ProviderUnavailableError(f"Provider unavailable: {exc}") from exc
        
        if any(pattern in error_str for pattern in ["invalid", "validation", "bad request", "400"]):
            raise ProviderValidationError(f"Invalid request: {exc}") from exc
        
        if any(pattern in error_str for pattern in ["500", "502", "503", "504", "server error"]):
            raise ProviderResponseError(f"Server error: {exc}") from exc
        
        # Default: raise as generic provider error
        from llm.exceptions import ProviderError
        raise ProviderError(f"Provider error: {exc}") from exc
    
    def _prepare_messages(self, prompt: str) -> list[dict[str, str]]:
        """Convert single prompt to messages format.
        
        Args:
            prompt: User prompt string
            
        Returns:
            List of message dictionaries
        """
        return [{"role": "user", "content": prompt}]