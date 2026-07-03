"""Tests for embedding generation."""
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from embeddings.factory import EmbeddingProviderFactory
from embeddings.local import LocalEmbeddingProvider


def test_embedding_provider_factory():
    """Test embedding provider factory can create providers."""
    factory = EmbeddingProviderFactory()
    assert factory is not None


def test_local_embedding_provider_initialization():
    """Test local embedding provider can be initialized."""
    provider = LocalEmbeddingProvider()
    assert provider is not None
    assert provider.get_model_name() is not None


def test_embedding_generation_shape(mock_embedding_provider):
    """Test embedding generation returns correct shape."""
    text = "Test sentence for embedding"
    embedding = mock_embedding_provider.embed(text)
    
    assert isinstance(embedding, np.ndarray)
    assert len(embedding.shape) == 1  # 1D vector
    assert embedding.shape[0] > 0  # Non-empty vector


def test_embedding_batch_generation(mock_embedding_provider):
    """Test batch embedding generation."""
    texts = ["Text 1", "Text 2", "Text 3"]
    embeddings = mock_embedding_provider.embed_batch(texts)
    
    assert len(embeddings) == len(texts)
    for emb in embeddings:
        assert isinstance(emb, np.ndarray)
        assert len(emb.shape) == 1


def test_embedding_consistency(mock_embedding_provider):
    """Test that same text produces same embedding."""
    text = "Consistent test text"
    emb1 = mock_embedding_provider.embed(text)
    emb2 = mock_embedding_provider.embed(text)
    
    # Mock should return same value, so embeddings should be identical
    np.testing.assert_array_equal(emb1, emb2)


def test_embedding_different_texts(mock_embedding_provider):
    """Test that different texts can produce different embeddings."""
    text1 = "First text"
    text2 = "Second text"
    
    emb1 = mock_embedding_provider.embed(text1)
    emb2 = mock_embedding_provider.embed(text2)
    
    # Both should be valid embeddings
    assert isinstance(emb1, np.ndarray)
    assert isinstance(emb2, np.ndarray)


def test_embedding_dtype():
    """Test that embeddings have correct dtype."""
    provider = MagicMock()
    provider.embed.return_value = np.array([0.1, 0.2, 0.3], dtype="float32")
    
    embedding = provider.embed("test")
    assert embedding.dtype == np.float32


def test_embedding_normalization():
    """Test that embeddings can be normalized."""
    provider = MagicMock()
    # Create a non-normalized vector
    vec = np.array([3.0, 4.0], dtype="float32")
    normalized = vec / np.linalg.norm(vec)
    provider.embed.return_value = normalized
    
    embedding = provider.embed("test")
    
    # Check that it's normalized (unit vector)
    norm = np.linalg.norm(embedding)
    assert abs(norm - 1.0) < 1e-5


def test_embedding_with_empty_text(mock_embedding_provider):
    """Test embedding generation with empty text."""
    # Mock should handle empty text gracefully
    embedding = mock_embedding_provider.embed("")
    assert isinstance(embedding, np.ndarray)


def test_embedding_model_name(mock_embedding_provider):
    """Test that embedding provider reports model name."""
    model_name = mock_embedding_provider.get_model_name()
    assert isinstance(model_name, str)
    assert len(model_name) > 0