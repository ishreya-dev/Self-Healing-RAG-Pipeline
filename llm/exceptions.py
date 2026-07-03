"""
Custom exceptions for LLM provider errors.

Provides specific exception types for different failure modes,
enabling proper error handling and failover logic.
"""
from __future__ import annotations


class ProviderError(Exception):
    """Base exception for all provider errors."""
    pass


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is unavailable or unreachable.
    
    Examples:
    - Connection refused
    - DNS resolution failure
    - Service down
    """
    pass


class ProviderRateLimitError(ProviderError):
    """Raised when a provider returns a rate limit error (429).
    
    This is a retryable error that should trigger failover.
    """
    pass


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request times out.
    
    This is a retryable error that should trigger failover.
    """
    pass


class ProviderAuthenticationError(ProviderError):
    """Raised when authentication with a provider fails.
    
    This is NOT retryable and should NOT trigger failover
    unless explicitly configured.
    """
    pass


class ProviderValidationError(ProviderError):
    """Raised when the request validation fails.
    
    Examples:
    - Invalid prompt
    - Invalid parameters
    - Model not found
    
    This is NOT retryable and should NOT trigger failover.
    """
    pass


class ProviderResponseError(ProviderError):
    """Raised when a provider returns an invalid response.
    
    Examples:
    - 5xx server errors
    - Malformed response
    - Unexpected response format
    """
    pass


class NoAvailableProviderError(ProviderError):
    """Raised when all providers in the priority list have failed."""
    pass