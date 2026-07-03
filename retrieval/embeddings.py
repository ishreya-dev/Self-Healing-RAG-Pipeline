"""
Embedding provider module.

Provides backward compatibility while using the new embedding factory.
"""
from __future__ import annotations

from typing import List

import numpy as np

from embeddings import get_embedding_provider as _get_embedding_provider
from observability.logger import get_logger

logger = get_logger(__name__)


def get_embedding_provider():
    """Get the singleton embedding provider instance.
    
    Returns:
        Embedding provider configured with settings from config.settings
    """
    return _get_embedding_provider()


# Backward compatibility: expose embed and embed_batch functions
def embed(text: str) -> np.ndarray:
    """Generate embedding for a single text.
    
    Args:
        text: Input text to embed
        
    Returns:
        Normalized embedding vector as float32 numpy array
    """
    provider = get_embedding_provider()
    return provider.embed(text)


def embed_batch(texts: List[str]) -> np.ndarray:
    """Generate embeddings for a batch of texts.
    
    Args:
        texts: List of input texts to embed
        
    Returns:
        Array of normalized embedding vectors as float32 numpy array
    """
    provider = get_embedding_provider()
    return provider.embed_batch(texts)
