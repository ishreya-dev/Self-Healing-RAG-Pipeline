"""
Embedding provider module.

Provides embedding generation with pluggable backends.
"""
from __future__ import annotations

from typing import Optional

from embeddings.factory import EmbeddingProviderFactory, get_embedding_factory
from embeddings.local import LocalEmbeddingProvider


def get_embedding_provider() -> LocalEmbeddingProvider:
    """Get the singleton embedding provider instance.
    
    Returns:
        Embedding provider configured with settings from config.settings
    """
    factory = get_embedding_factory()
    return factory.create()


def get_embedding_provider_with_type(provider_type: str, **kwargs):
    """Get an embedding provider of a specific type.
    
    Args:
        provider_type: Provider type (e.g., "local", "openai")
        **kwargs: Additional provider-specific arguments
        
    Returns:
        Embedding provider instance
    """
    factory = get_embedding_factory()
    return factory.create(provider_type=provider_type, **kwargs)