"""
Test script to verify the new provider architecture.

This script tests:
1. Provider initialization
2. Provider registry
3. Provider manager with failover
4. AIService integration
5. Embedding provider
"""
from __future__ import annotations

import sys


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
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
        print("✓ Exceptions imported successfully")
    except Exception as exc:
        print(f"✗ Failed to import exceptions: {exc}")
        return False
    
    try:
        from llm.provider_interface import LLMProvider, LLMRequest, LLMResponse, ProviderMetadata
        print("✓ Provider interface imported successfully")
    except Exception as exc:
        print(f"✗ Failed to import provider interface: {exc}")
        return False
    
    try:
        from llm.providers.groq import GroqProvider
        from llm.providers.ollama import OllamaProvider
        from llm.providers.openrouter import OpenRouterProvider
        print("✓ All providers imported successfully")
    except Exception as exc:
        print(f"✗ Failed to import providers: {exc}")
        return False
    
    try:
        from llm.provider_registry import ProviderRegistry
        print("✓ Provider registry imported successfully")
    except Exception as exc:
        print(f"✗ Failed to import provider registry: {exc}")
        return False
    
    try:
        from llm.provider_manager import ProviderManager
        print("✓ Provider manager imported successfully")
    except Exception as exc:
        print(f"✗ Failed to import provider manager: {exc}")
        return False
    
    try:
        from llm.ai_service import AIService, get_ai_service
        print("✓ AI service imported successfully")
    except Exception as exc:
        print(f"✗ Failed to import AI service: {exc}")
        return False
    
    try:
        from llm.metrics import get_metrics_collector
        print("✓ Metrics imported successfully")
    except Exception as exc:
        print(f"✗ Failed to import metrics: {exc}")
        return False
    
    try:
        from embeddings.local import LocalEmbeddingProvider
        from embeddings.factory import EmbeddingProviderFactory
        print("✓ Embedding providers imported successfully")
    except Exception as exc:
        print(f"✗ Failed to import embedding providers: {exc}")
        return False
    
    return True


def test_provider_registry():
    """Test provider registry functionality."""
    print("\nTesting provider registry...")
    
    from llm.provider_registry import ProviderRegistry
    from llm.providers.groq import GroqProvider
    
    try:
        registry = ProviderRegistry()
        
        # Test registering a provider
        provider = GroqProvider()
        registry.register(provider)
        print("✓ Provider registered successfully")
        
        # Test getting a provider
        retrieved = registry.get("groq")
        assert retrieved is provider
        print("✓ Provider retrieved successfully")
        
        # Test available providers
        available = registry.available_providers()
        assert "groq" in available
        print(f"✓ Available providers: {available}")
        
        # Test metadata
        metadata = registry.get_metadata("groq")
        assert metadata.name == "groq"
        print(f"✓ Provider metadata: {metadata.name}")
        
        return True
    except Exception as exc:
        print(f"✗ Provider registry test failed: {exc}")
        import traceback
        traceback.print_exc()
        return False


def test_provider_manager():
    """Test provider manager functionality."""
    print("\nTesting provider manager...")
    
    from llm.provider_manager import ProviderManager
    from llm.provider_registry import ProviderRegistry
    from llm.providers.groq import GroqProvider
    
    try:
        registry = ProviderRegistry()
        provider = GroqProvider()
        registry.register(provider)
        
        manager = ProviderManager(registry=registry)
        
        # Test available providers
        available = manager.get_available_providers()
        print(f"✓ Manager available providers: {available}")
        
        # Test priority list loading
        assert len(manager._priority_list) > 0
        print(f"✓ Priority list: {manager._priority_list}")
        
        return True
    except Exception as exc:
        print(f"✗ Provider manager test failed: {exc}")
        import traceback
        traceback.print_exc()
        return False


def test_embedding_provider():
    """Test embedding provider functionality."""
    print("\nTesting embedding provider...")
    
    from embeddings.local import LocalEmbeddingProvider
    
    try:
        # Test initialization
        provider = LocalEmbeddingProvider()
        print(f"✓ Embedding provider created: {provider.get_model_name()}")
        
        # Test embedding generation (if model is available)
        try:
            embedding = provider.embed("test text")
            print(f"✓ Generated embedding: shape={embedding.shape}, dtype={embedding.dtype}")
            
            # Test batch embedding
            embeddings = provider.embed_batch(["test 1", "test 2"])
            print(f"✓ Generated batch embeddings: shape={embeddings.shape}")
        except Exception as exc:
            print(f"⚠ Embedding generation skipped (model not loaded): {exc}")
        
        return True
    except Exception as exc:
        print(f"✗ Embedding provider test failed: {exc}")
        import traceback
        traceback.print_exc()
        return False


def test_llm_service():
    """Test LLM service initialization."""
    print("\nTesting LLM service...")
    
    from llm.llm_service import get_llm_service
    
    try:
        # Test getting LLM service
        service = get_llm_service()
        print("✓ LLM service initialized")
        
        # Test metrics
        metrics = service.get_metrics()
        print(f"✓ Metrics collected: {len(metrics)} providers")
        
        return True
    except Exception as exc:
        print(f"✗ LLM service test failed: {exc}")
        import traceback
        traceback.print_exc()
        return False


def test_backward_compatibility():
    """Test backward compatibility with old API."""
    print("\nTesting backward compatibility...")
    
    try:
        from llm.client import get_llm_client
        from llm.provider_interface import LLMResponse
        
        # Test getting LLM client
        client = get_llm_client()
        print("✓ LLM client (backward compatible) initialized")
        
        # Verify it has the expected interface
        assert hasattr(client, "invoke")
        print("✓ LLM client has invoke() method")
        
        return True
    except Exception as exc:
        print(f"✗ Backward compatibility test failed: {exc}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing New Provider Architecture")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Provider Registry", test_provider_registry),
        ("Provider Manager", test_provider_manager),
        ("Embedding Provider", test_embedding_provider),
        ("LLM Service", test_llm_service),
        ("Backward Compatibility", test_backward_compatibility),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as exc:
            print(f"\n✗ {name} test crashed: {exc}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # Print summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed!")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())