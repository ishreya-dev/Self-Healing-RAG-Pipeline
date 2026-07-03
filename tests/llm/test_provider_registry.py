"""Tests for LLM provider registry."""
import pytest
from unittest.mock import MagicMock, patch

from llm.provider_registry import ProviderRegistry
from llm.provider_interface import ProviderMetadata


def test_provider_registration():
    """Test registering a provider in the registry."""
    registry = ProviderRegistry()
    mock_provider = MagicMock()
    mock_provider.metadata = ProviderMetadata(
        name="test-provider",
        provider_type="test",
        models=["test-model"],
        supports_streaming=False,
        priority=1,
    )
    
    registry.register(mock_provider)
    assert "test-provider" in registry.available_providers()


def test_provider_retrieval():
    """Test retrieving a provider from the registry."""
    registry = ProviderRegistry()
    mock_provider = MagicMock()
    mock_provider.metadata = ProviderMetadata(
        name="test-provider",
        provider_type="test",
        models=["test-model"],
        supports_streaming=False,
        priority=1,
    )
    
    registry.register(mock_provider)
    retrieved = registry.get("test-provider")
    assert retrieved is mock_provider


def test_provider_registry_available_providers():
    """Test listing available providers."""
    registry = ProviderRegistry()
    
    mock_provider1 = MagicMock()
    mock_provider1.metadata = ProviderMetadata(
        name="provider-a",
        provider_type="test",
        models=["model-a"],
        supports_streaming=False,
        priority=1,
    )
    
    mock_provider2 = MagicMock()
    mock_provider2.metadata = ProviderMetadata(
        name="provider-b",
        provider_type="test",
        models=["model-b"],
        supports_streaming=False,
        priority=2,
    )
    
    registry.register(mock_provider1)
    registry.register(mock_provider2)
    
    available = registry.available_providers()
    assert "provider-a" in available
    assert "provider-b" in available


def test_provider_registry_get_metadata():
    """Test retrieving provider metadata."""
    registry = ProviderRegistry()
    mock_provider = MagicMock()
    metadata = ProviderMetadata(
        name="test-provider",
        provider_type="test",
        models=["test-model"],
        supports_streaming=True,
        priority=5,
    )
    mock_provider.metadata = metadata
    
    registry.register(mock_provider)
    retrieved_metadata = registry.get_metadata("test-provider")
    
    assert retrieved_metadata.name == "test-provider"
    assert retrieved_metadata.provider_type == "test"
    assert retrieved_metadata.supports_streaming is True
    assert retrieved_metadata.priority == 5


def test_provider_registry_unregister():
    """Test unregistering a provider."""
    registry = ProviderRegistry()
    mock_provider = MagicMock()
    mock_provider.metadata = ProviderMetadata(
        name="test-provider",
        provider_type="test",
        models=["test-model"],
        supports_streaming=False,
        priority=1,
    )
    
    registry.register(mock_provider)
    assert "test-provider" in registry.available_providers()
    
    registry.unregister("test-provider")
    assert "test-provider" not in registry.available_providers()


def test_provider_registry_get_nonexistent():
    """Test retrieving a non-existent provider returns None."""
    registry = ProviderRegistry()
    assert registry.get("nonexistent") is None
    assert registry.get_metadata("nonexistent") is None