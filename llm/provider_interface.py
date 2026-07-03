"""
LLM Provider interface and data structures.

Defines the contract that all LLM providers must implement,
plus common data structures for requests and responses.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LLMResponse:
    """Standardized LLM response wrapper.
    
    Attributes:
        content: Generated text content
        model: Model that generated the response
        provider: Provider that served the request
        usage: Token usage information (if available)
        metadata: Additional provider-specific metadata
    """
    content: str
    model: str = ""
    provider: str = ""
    usage: Optional[Dict[str, int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMRequest:
    """Standardized LLM request structure.
    
    Attributes:
        messages: List of message dictionaries with 'role' and 'content'
        model: Model identifier (provider-specific)
        temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative)
        max_tokens: Maximum tokens to generate
        response_format_json: If True, request JSON response format
        extra_params: Additional provider-specific parameters
    """
    messages: List[Dict[str, str]]
    model: str
    temperature: float = 0.0
    max_tokens: int = 500
    response_format_json: bool = False
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderMetadata:
    """Provider capability metadata.
    
    Attributes:
        name: Provider identifier (e.g., "groq", "ollama", "openrouter")
        provider_type: Backward-compatible provider category string
        supports_streaming: Whether provider supports streaming responses
        supports_json: Whether provider supports JSON response format
        supports_tools: Whether provider supports function/tool calling
        supports_vision: Whether provider supports image inputs
        supports_reasoning: Whether provider supports extended reasoning
        max_context_length: Maximum context length in tokens (0 if unknown)
        max_output_tokens: Maximum output tokens per request (0 if unlimited)
        models: List of available models (empty if dynamic)
    """
    name: str
    provider_type: str = ""
    supports_streaming: bool = False
    supports_json: bool = False
    supports_tools: bool = False
    supports_vision: bool = False
    supports_reasoning: bool = False
    max_context_length: int = 0
    max_output_tokens: int = 0
    priority: int = 0
    models: List[str] = field(default_factory=list)


class LLMProvider(ABC):
    """Abstract base class for all LLM providers.
    
    All provider implementations must inherit from this class
    and implement the generate() method.
    """
    
    def __init__(self):
        """Initialize provider."""
        self._client = None
    
    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a response from the LLM.
        
        Args:
            request: Standardized LLM request
            
        Returns:
            LLMResponse with generated content
            
        Raises:
            ProviderError: On provider-specific errors
        """
        pass
    
    @abstractmethod
    def get_metadata(self) -> ProviderMetadata:
        """Get provider metadata and capabilities.
        
        Returns:
            ProviderMetadata with provider information
        """
        pass
    
    def _get_client(self):
        """Get or create the provider client (lazy initialization).
        
        Subclasses should override this to implement client reuse.
        
        Returns:
            Provider client instance
        """
        return self._client
    
    def _create_client(self):
        """Create a new client instance.
        
        Subclasses should override this to implement client creation.
        
        Returns:
            New provider client instance
        """
        raise NotImplementedError("Provider must implement _create_client()")