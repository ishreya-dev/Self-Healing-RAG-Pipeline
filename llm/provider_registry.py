"""
LLM Provider registry.

Stores and manages available LLM providers.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from llm.provider_interface import LLMProvider, ProviderMetadata
from observability.logger import get_logger

logger = get_logger(__name__)


def _extract_metadata(provider: LLMProvider) -> Optional[ProviderMetadata]:
    """Get a provider's metadata, preferring a `.metadata` attribute if present
    (e.g. set directly on test doubles) and falling back to calling
    `get_metadata()` for real provider implementations.

    Args:
        provider: Provider instance (real or mock)

    Returns:
        ProviderMetadata, or None if it could not be determined
    """
    metadata = getattr(provider, "metadata", None)
    if metadata is None:
        metadata = provider.get_metadata()
    return metadata


class ProviderRegistry:
    """Registry of available LLM providers.
    
    Stores provider instances and provides lookup by name.
    """
    
    def __init__(self):
        """Initialize empty provider registry."""
        self._providers: Dict[str, LLMProvider] = {}
    
    def register(self, provider: LLMProvider) -> None:
        """Register a provider instance.
        
        Args:
            provider: Provider instance to register
            
        Raises:
            ValueError: If provider with same name already registered
        """
        metadata = _extract_metadata(provider)
        name = metadata.name
        
        if name in self._providers:
            raise ValueError(
                f"Provider '{name}' is already registered. "
                f"Unregister it first before re-registering."
            )
        
        self._providers[name] = provider
        logger.info(
            f"Registered provider: {name}",
            extra={"fields": {"provider": name, "metadata": metadata}},
        )
    
    def unregister(self, name: str) -> None:
        """Unregister a provider.
        
        Args:
            name: Provider name to unregister
            
        Raises:
            KeyError: If provider not found
        """
        if name not in self._providers:
            raise KeyError(f"Provider '{name}' is not registered")
        
        del self._providers[name]
        logger.info(f"Unregistered provider: {name}")
    
    def get(self, name: str) -> Optional[LLMProvider]:
        """Get provider by name.
        
        Args:
            name: Provider name
            
        Returns:
            Provider instance, or None if not registered
        """
        return self._providers.get(name)
    
    def available_providers(self) -> List[str]:
        """Get list of all registered provider names.
        
        Returns:
            List of provider names
        """
        return list(self._providers.keys())
    
    def get_metadata(self, name: str) -> Optional[ProviderMetadata]:
        """Get metadata for a specific provider.
        
        Args:
            name: Provider name
            
        Returns:
            ProviderMetadata for the provider, or None if not registered
        """
        provider = self.get(name)
        if provider is None:
            return None
        return _extract_metadata(provider)
    
    def get_all_metadata(self) -> Dict[str, ProviderMetadata]:
        """Get metadata for all registered providers.
        
        Returns:
            Dictionary mapping provider names to their metadata
        """
        return {name: _extract_metadata(provider) for name, provider in self._providers.items()}
    
    def clear(self) -> None:
        """Clear all registered providers."""
        self._providers.clear()
        logger.debug("Cleared all registered providers")