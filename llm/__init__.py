"""
LLM Provider module initialization.

Sets up the provider registry and manager with all available providers.
"""
from __future__ import annotations

from llm.client import LLMClient, get_llm_client
from llm.llm_service import AIService, LLMService, get_ai_service, get_llm_service
from llm.provider_manager import ProviderManager
from llm.provider_registry import ProviderRegistry
from llm.providers.groq import GroqProvider
from llm.providers.ollama import OllamaProvider
from llm.providers.openrouter import OpenRouterProvider
from observability.logger import get_logger

logger = get_logger(__name__)


def initialize_providers() -> ProviderManager:
    """Initialize and configure all LLM providers.
    
    Creates provider instances, registers them, and returns a configured
    ProviderManager ready for use.
    
    Returns:
        ProviderManager with all providers registered
    """
    # Create registry
    registry = ProviderRegistry()
    
    # Create and register providers
    providers_to_register = []
    
    # Try to register Groq
    try:
        groq = GroqProvider()
        providers_to_register.append(("groq", groq))
        logger.info("Groq provider initialized")
    except Exception as exc:
        logger.warning(f"Failed to initialize Groq provider: {exc}")
    
    # Try to register Ollama
    try:
        ollama = OllamaProvider()
        providers_to_register.append(("ollama", ollama))
        logger.info("Ollama provider initialized")
    except Exception as exc:
        logger.warning(f"Failed to initialize Ollama provider: {exc}")
    
    # Try to register OpenRouter
    try:
        openrouter = OpenRouterProvider()
        providers_to_register.append(("openrouter", openrouter))
        logger.info("OpenRouter provider initialized")
    except Exception as exc:
        logger.warning(f"Failed to initialize OpenRouter provider: {exc}")
    
    # Register all successfully initialized providers
    for name, provider in providers_to_register:
        try:
            registry.register(provider)
        except Exception as exc:
            logger.error(f"Failed to register provider {name}: {exc}")
    
    # Create and return provider manager
    manager = ProviderManager(registry=registry)
    
    available = manager.get_available_providers()
    logger.info(
        f"Provider initialization complete. Available providers: {available}",
        extra={"fields": {"available_providers": available}},
    )
    
    return manager


# Global provider manager instance
_provider_manager: ProviderManager | None = None


def get_provider_manager() -> ProviderManager:
    """Get the global provider manager instance.
    
    Returns:
        ProviderManager singleton instance
    """
    global _provider_manager
    if _provider_manager is None:
        _provider_manager = initialize_providers()
    return _provider_manager


__all__ = [
    # Preferred API
    "LLMService",
    "get_llm_service",
    # Deprecated but maintained for backward compatibility
    "AIService",
    "get_ai_service",
    # Backward compatibility
    "LLMClient",
    "get_llm_client",
    # Provider management
    "ProviderManager",
    "get_provider_manager",
    "initialize_providers",
]
