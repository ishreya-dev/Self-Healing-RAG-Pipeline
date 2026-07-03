"""
Embedding provider factory.

Creates embedding provider instances based on configuration.
"""
from __future__ import annotations

from config.settings import settings
from embeddings.local import LocalEmbeddingProvider
from observability.logger import get_logger

logger = get_logger(__name__)


class EmbeddingProviderFactory:
    """Factory for creating embedding provider instances.
    
    Creates the appropriate embedding provider based on configuration.
    """
    
    @staticmethod
    def create(provider_type: Optional[str] = None, **kwargs):
        """Create an embedding provider instance.
        
        Args:
            provider_type: Provider type (e.g., "local", "openai", "openrouter")
                          Uses settings.EMBEDDING_PROVIDER if not provided
            **kwargs: Additional provider-specific arguments
            
        Returns:
            Embedding provider instance
            
        Raises:
            ValueError: If provider type is not supported
        """
        provider_type = provider_type or getattr(settings, "EMBEDDING_PROVIDER", "local")
        provider_type = provider_type.lower().strip()
        
        logger.info(
            f"Creating embedding provider: {provider_type}",
            extra={"fields": {"provider_type": provider_type}},
        )
        
        if provider_type == "local":
            return LocalEmbeddingProvider(**kwargs)
        
        # Future providers can be added here
        # elif provider_type == "openai":
        #     return OpenAIEmbeddingProvider(**kwargs)
        # elif provider_type == "openrouter":
        #     return OpenRouterEmbeddingProvider(**kwargs)
        
        raise ValueError(
            f"Unsupported embedding provider: {provider_type}. "
            f"Supported providers: local"
        )


# Singleton instance
_factory: Optional[EmbeddingProviderFactory] = None


def get_embedding_factory() -> EmbeddingProviderFactory:
    """Get the global embedding provider factory instance.
    
    Returns:
        EmbeddingProviderFactory singleton instance
    """
    global _factory
    if _factory is None:
        _factory = EmbeddingProviderFactory()
    return _factory