"""Health and diagnostics service implementation."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config.settings import settings
from embeddings.factory import get_embedding_factory
from embeddings.local import LocalEmbeddingProvider
from llm.metrics import get_metrics_collector
from llm.provider_manager import ProviderManager
from llm.provider_registry import ProviderRegistry
from observability.logger import get_logger
from retrieval.chunk_store import get_chunk_store
from retrieval.embeddings import get_embedding_provider
from retrieval.faiss_index import _load_index, _clear_index_cache

logger = get_logger(__name__)


class HealthService:
    """Health and diagnostics service.
    
    Provides health checks, detailed diagnostics, and metrics collection
    for the Self-Healing RAG system.
    """
    
    def __init__(self):
        """Initialize health service."""
        self._start_time = time.time()
        self._metrics_collector = get_metrics_collector()
        self._provider_manager: Optional[ProviderManager] = None
        self._provider_registry: Optional[ProviderRegistry] = None
    
    def _get_provider_manager(self) -> ProviderManager:
        """Get or create provider manager instance.
        
        Returns:
            ProviderManager instance
        """
        if self._provider_manager is None:
            try:
                from llm import get_provider_manager
                self._provider_manager = get_provider_manager()
            except Exception as exc:
                logger.warning(f"Could not get provider manager: {exc}")
                # Create a minimal provider manager for health checks
                self._provider_manager = ProviderManager()
        return self._provider_manager
    
    def _get_provider_registry(self) -> ProviderRegistry:
        """Get or create provider registry instance.
        
        Returns:
            ProviderRegistry instance
        """
        if self._provider_registry is None:
            try:
                self._provider_registry = self._get_provider_manager().get_registry()
            except Exception as exc:
                logger.warning(f"Could not get provider registry: {exc}")
                self._provider_registry = ProviderRegistry()
        return self._provider_registry
    
    def check_health(self) -> Dict[str, Any]:
        """Fast health check - liveness/readiness probe.
        
        This is optimized for speed (<10ms target) and only checks local resources.
        Does NOT contact external LLM providers.
        
        Returns:
            Health check response dictionary
        """
        logger.info("Health check started")
        start_time = time.time()
        
        try:
            # Check FAISS index (local resource)
            index_loaded = False
            try:
                index_path = settings.faiss_index_path
                index_loaded = index_path and __import__('os').path.exists(index_path)
            except Exception as exc:
                logger.debug(f"FAISS index check failed: {exc}")
            
            # Check embedding provider (local resource)
            embedding_status = "healthy"
            embedding_provider = "local"
            embedding_model = settings.embedding_model
            
            try:
                embedder = get_embedding_provider()
                if hasattr(embedder, 'get_model_name'):
                    embedding_model = embedder.get_model_name()
            except Exception as exc:
                logger.debug(f"Embedding provider check failed: {exc}")
                embedding_status = "unhealthy"
            
            # Determine overall status
            overall_status = "healthy" if index_loaded and embedding_status == "healthy" else "unhealthy"
            
            response = {
                "status": overall_status,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "version": "1.0.0",
                "services": {
                    "api": "healthy",
                    "faiss": {
                        "status": "healthy" if index_loaded else "unhealthy",
                        "index_loaded": index_loaded,
                    },
                    "embeddings": {
                        "provider": embedding_provider,
                        "model": embedding_model,
                        "status": embedding_status,
                    },
                },
            }
            
            elapsed_ms = (time.time() - start_time) * 1000
            logger.info(
                "Health check completed",
                extra={"fields": {"status": overall_status, "elapsed_ms": round(elapsed_ms, 2)}},
            )
            
            return response
            
        except Exception as exc:
            logger.error(f"Health check failed: {exc}", exc_info=True)
            return {
                "status": "unhealthy",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "version": "1.0.0",
                "services": {
                    "api": "unhealthy",
                    "faiss": {"status": "unknown", "index_loaded": False},
                    "embeddings": {"provider": "unknown", "model": "unknown", "status": "unknown"},
                },
            }
    
    def check_detailed_health(self) -> Dict[str, Any]:
        """Detailed health check with full diagnostics.
        
        Checks all services including external LLM providers with lightweight
        connectivity checks. Never fails the entire endpoint if one provider fails.
        
        Returns:
            Detailed health check response dictionary
        """
        logger.info("Detailed diagnostics requested")
        start_time = time.time()
        
        try:
            # API status (always healthy if we reach here)
            api_status = "healthy"
            
            # FAISS detailed info
            faiss_info = self._check_faiss_detailed()
            
            # Embedding provider detailed info
            embedding_info = self._check_embeddings_detailed()
            
            # LLM providers detailed info
            llm_info = self._check_llm_providers_detailed()
            
            # Knowledge base info
            kb_info = self._check_knowledge_base()
            
            # Configuration info
            config_info = self._get_config_info()
            
            # Determine overall status
            all_services = [api_status, faiss_info.get("status"), 
                          embedding_info.get("status")]
            
            for provider_info in llm_info.get("providers", {}).values():
                if provider_info.get("status") == "unhealthy":
                    all_services.append("unhealthy")
            
            overall_status = "healthy" if all(s == "healthy" for s in all_services) else "unhealthy"
            
            response = {
                "status": overall_status,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "services": {
                    "faiss": faiss_info,
                    "embeddings": embedding_info,
                    "llm": llm_info,
                    "knowledge_base": kb_info,
                    "configuration": config_info,
                },
            }
            
            elapsed_ms = (time.time() - start_time) * 1000
            logger.info(
                "Detailed diagnostics completed",
                extra={"fields": {"status": overall_status, "elapsed_ms": round(elapsed_ms, 2)}},
            )
            
            return response
            
        except Exception as exc:
            logger.error(f"Detailed health check failed: {exc}", exc_info=True)
            return {
                "status": "unhealthy",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "services": {},
            }
    
    def _check_faiss_detailed(self) -> Dict[str, Any]:
        """Check FAISS index with detailed information.
        
        Returns:
            FAISS health information
        """
        try:
            index_path = settings.faiss_index_path
            index_exists = __import__('os').path.exists(index_path)
            
            if not index_exists:
                return {
                    "status": "unhealthy",
                    "loaded": False,
                    "vectors": 0,
                    "dimension": 0,
                    "path": index_path,
                }
            
            # Try to load index to get detailed info
            try:
                index = _load_index()
                return {
                    "status": "healthy",
                    "loaded": True,
                    "vectors": index.ntotal,
                    "dimension": index.d,
                    "path": index_path,
                }
            except Exception as exc:
                logger.warning(f"FAISS index exists but failed to load: {exc}")
                return {
                    "status": "unhealthy",
                    "loaded": False,
                    "vectors": 0,
                    "dimension": 0,
                    "path": index_path,
                    "error": str(exc),
                }
                
        except Exception as exc:
            logger.error(f"FAISS detailed check failed: {exc}")
            return {
                "status": "unhealthy",
                "loaded": False,
                "vectors": 0,
                "dimension": 0,
                "error": str(exc),
            }
    
    def _check_embeddings_detailed(self) -> Dict[str, Any]:
        """Check embedding provider with detailed information.
        
        Returns:
            Embedding provider health information
        """
        try:
            provider_type = getattr(settings, "EMBEDDING_PROVIDER", "local")
            model_name = getattr(settings, "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
            
            loaded = False
            try:
                embedder = get_embedding_provider()
                # Try a simple embedding to verify it works
                if isinstance(embedder, LocalEmbeddingProvider):
                    _ = embedder.embed("test")
                    loaded = True
            except Exception as exc:
                logger.warning(f"Embedding provider test failed: {exc}")
            
            return {
                "status": "healthy" if loaded else "unhealthy",
                "provider": provider_type,
                "model": model_name,
                "loaded": loaded,
            }
            
        except Exception as exc:
            logger.error(f"Embedding detailed check failed: {exc}")
            return {
                "status": "unhealthy",
                "provider": "unknown",
                "model": "unknown",
                "loaded": False,
                "error": str(exc),
            }
    
    def _check_llm_providers_detailed(self) -> Dict[str, Any]:
        """Check LLM providers with lightweight health checks.
        
        Returns:
            LLM providers health information
        """
        try:
            priority_list = self._parse_priority_list()
            registry = self._get_provider_registry()
            
            providers_info = {}
            
            # Check all configured providers
            for provider_name in ["groq", "ollama", "openrouter"]:
                providers_info[provider_name] = self._check_single_provider(
                    provider_name, registry
                )
            
            # Determine active provider
            active_provider = None
            for provider_name in priority_list:
                if provider_name in providers_info and providers_info[provider_name].get("healthy"):
                    active_provider = provider_name
                    break
            
            return {
                "status": "healthy" if active_provider else "unhealthy",
                "priority": priority_list,
                "active_provider": active_provider,
                "providers": providers_info,
            }
            
        except Exception as exc:
            logger.error(f"LLM providers detailed check failed: {exc}")
            return {
                "status": "unhealthy",
                "priority": [],
                "active_provider": None,
                "providers": {},
                "error": str(exc),
            }
    
    def _check_single_provider(self, provider_name: str, registry: ProviderRegistry) -> Dict[str, Any]:
        """Check a single LLM provider with lightweight health check.
        
        Args:
            provider_name: Provider name to check
            registry: Provider registry instance
            
        Returns:
            Provider health information
        """
        try:
            # Check if provider is registered
            registered = provider_name in registry.available_providers()
            
            if not registered:
                # Check if it's configured in settings
                configured = self._is_provider_configured(provider_name)
                return {
                    "configured": configured,
                    "healthy": False,
                    "model": self._get_provider_model(provider_name),
                    "error": "Provider not registered",
                }
            
            # Get provider metadata
            try:
                metadata = registry.get_metadata(provider_name)
                model = self._get_provider_model(provider_name)
                
                # Lightweight health check - just verify provider is responsive
                # Don't make expensive LLM calls
                healthy = True
                error = None
                
                # Try a minimal connectivity check if possible
                try:
                    provider = registry.get(provider_name)
                    # Check if provider has a health check method
                    if hasattr(provider, 'health_check'):
                        healthy = provider.health_check()
                except Exception as exc:
                    healthy = False
                    error = str(exc)
                    logger.warning(f"Provider {provider_name} health check failed: {exc}")
                
                return {
                    "configured": True,
                    "healthy": healthy,
                    "model": model,
                    "error": error,
                }
                
            except Exception as exc:
                logger.warning(f"Could not get metadata for provider {provider_name}: {exc}")
                return {
                    "configured": True,
                    "healthy": False,
                    "model": self._get_provider_model(provider_name),
                    "error": str(exc),
                }
                
        except Exception as exc:
            logger.error(f"Provider {provider_name} check failed: {exc}")
            return {
                "configured": self._is_provider_configured(provider_name),
                "healthy": False,
                "model": self._get_provider_model(provider_name),
                "error": str(exc),
            }
    
    def _is_provider_configured(self, provider_name: str) -> bool:
        """Check if a provider is configured in settings.
        
        Args:
            provider_name: Provider name
            
        Returns:
            True if provider is configured
        """
        try:
            if provider_name == "groq":
                return bool(getattr(settings, "groq_model", None))
            elif provider_name == "ollama":
                return bool(getattr(settings, "ollama_model", None))
            elif provider_name == "openrouter":
                return bool(getattr(settings, "openrouter_model", None))
        except Exception:
            pass
        return False
    
    def _get_provider_model(self, provider_name: str) -> Optional[str]:
        """Get the model name for a provider from settings.
        
        Args:
            provider_name: Provider name
            
        Returns:
            Model name or None
        """
        try:
            model_map = {
                "groq": settings.groq_model,
                "ollama": settings.ollama_model,
                "openrouter": settings.openrouter_model,
            }
            return model_map.get(provider_name)
        except Exception:
            return None
    
    def _parse_priority_list(self) -> List[str]:
        """Parse provider priority list from settings.
        
        Returns:
            List of provider names in priority order
        """
        try:
            priority_str = getattr(settings, "LLM_PRIORITY", "groq,ollama,openrouter")
            return [p.strip().lower() for p in priority_str.split(",") if p.strip()]
        except Exception:
            return ["groq", "ollama", "openrouter"]
    
    def _check_knowledge_base(self) -> Dict[str, Any]:
        """Check knowledge base status.
        
        Returns:
            Knowledge base information
        """
        try:
            chunk_store = get_chunk_store()
            chunks = chunk_store.get_all() if hasattr(chunk_store, 'get_all') else []
            
            return {
                "status": "healthy",
                "indexed_documents": len(set(chunk.get("doc_id") for chunk in chunks)) if chunks else 0,
                "indexed_chunks": len(chunks),
                "chunk_store_path": settings.chunk_store_path,
            }
        except Exception as exc:
            logger.error(f"Knowledge base check failed: {exc}")
            return {
                "status": "unhealthy",
                "indexed_documents": 0,
                "indexed_chunks": 0,
                "error": str(exc),
            }
    
    def _get_config_info(self) -> Dict[str, Any]:
        """Get configuration information.
        
        Returns:
            Configuration information
        """
        try:
            return {
                "embedding_provider": settings.embedding_provider,
                "embedding_model": settings.embedding_model,
                "llm_priority": self._parse_priority_list(),
                "max_retries": settings.max_retries,
                "critic_mode": settings.critic_mode,
                "top_k": settings.top_k,
            }
        except Exception as exc:
            logger.error(f"Config info retrieval failed: {exc}")
            return {
                "error": str(exc),
            }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get runtime metrics.
        
        Returns:
            Metrics response dictionary
        """
        logger.info("Metrics requested")
        start_time = time.time()
        
        try:
            # Application metrics
            uptime_seconds = time.time() - self._start_time
            
            # Knowledge base metrics
            kb_metrics = self._get_knowledge_base_metrics()
            
            # LLM metrics
            llm_metrics = self._get_llm_metrics()
            
            # Pipeline metrics
            pipeline_metrics = self._get_pipeline_metrics()
            
            # Performance metrics
            performance_metrics = self._get_performance_metrics()
            
            response = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "application": {
                    "uptime_seconds": round(uptime_seconds, 2),
                    "version": "1.0.0",
                },
                "knowledge_base": kb_metrics,
                "llm": llm_metrics,
                "pipeline": pipeline_metrics,
                "performance": performance_metrics,
            }
            
            elapsed_ms = (time.time() - start_time) * 1000
            logger.info(
                "Metrics collected",
                extra={"fields": {"elapsed_ms": round(elapsed_ms, 2)}},
            )
            
            return response
            
        except Exception as exc:
            logger.error(f"Metrics collection failed: {exc}", exc_info=True)
            return {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "application": {"uptime_seconds": 0, "version": "1.0.0"},
                "knowledge_base": {},
                "llm": {},
                "pipeline": {},
                "performance": {},
                "error": str(exc),
            }
    
    def _get_knowledge_base_metrics(self) -> Dict[str, Any]:
        """Get knowledge base metrics.
        
        Returns:
            Knowledge base metrics
        """
        try:
            chunk_store = get_chunk_store()
            chunks = chunk_store.get_all() if hasattr(chunk_store, 'get_all') else []
            
            # Get embedding dimension
            dimension = 0
            try:
                embedder = get_embedding_provider()
                if hasattr(embedder, 'embed'):
                    test_embed = embedder.embed("test")
                    dimension = len(test_embed)
            except Exception:
                pass
            
            return {
                "indexed_documents": len(set(chunk.get("doc_id") for chunk in chunks)) if chunks else 0,
                "indexed_chunks": len(chunks),
                "embedding_dimension": dimension,
            }
        except Exception as exc:
            logger.error(f"Knowledge base metrics failed: {exc}")
            return {
                "indexed_documents": 0,
                "indexed_chunks": 0,
                "embedding_dimension": 0,
            }
    
    def _get_llm_metrics(self) -> Dict[str, Any]:
        """Get LLM provider metrics.
        
        Returns:
            LLM metrics
        """
        try:
            metrics = self._metrics_collector.get_all_metrics()
            return {
                "configured_providers": self._parse_priority_list(),
                "provider_priority": self._parse_priority_list(),
                "provider_metrics": metrics,
            }
        except Exception as exc:
            logger.error(f"LLM metrics failed: {exc}")
            return {
                "configured_providers": [],
                "provider_priority": [],
                "provider_metrics": {},
            }
    
    def _get_pipeline_metrics(self) -> Dict[str, Any]:
        """Get pipeline performance metrics.
        
        Returns:
            Pipeline metrics
        """
        try:
            metrics = self._metrics_collector.get_all_metrics()
            
            # Aggregate metrics across all providers
            total_requests = 0
            successful_responses = 0
            retries = 0
            fallbacks = 0
            
            for provider_metrics in metrics.values():
                total_requests += provider_metrics.get("success_count", 0) + provider_metrics.get("failure_count", 0)
                successful_responses += provider_metrics.get("success_count", 0)
                retries += provider_metrics.get("retry_count", 0)
                fallbacks += provider_metrics.get("fallback_count", 0)
            
            return {
                "total_requests_handled": total_requests,
                "successful_responses": successful_responses,
                "retries": retries,
                "fallback_responses": fallbacks,
            }
        except Exception as exc:
            logger.error(f"Pipeline metrics failed: {exc}")
            return {
                "total_requests_handled": 0,
                "successful_responses": 0,
                "retries": 0,
                "fallback_responses": 0,
            }
    
    def _get_performance_metrics(self) -> Dict[str, Any]:
        """Get performance metrics.
        
        Returns:
            Performance metrics
        """
        try:
            metrics = self._metrics_collector.get_all_metrics()
            
            # Calculate average latencies across all providers
            retrieval_latencies = []
            generation_latencies = []
            
            for provider_metrics in metrics.values():
                avg_latency = provider_metrics.get("average_latency", 0.0)
                if avg_latency > 0:
                    generation_latencies.append(avg_latency)
            
            avg_generation_latency = sum(generation_latencies) / len(generation_latencies) if generation_latencies else 0.0
            
            return {
                "average_retrieval_latency_seconds": 0.0,  # Retrieval latency is not tracked yet in this release.
                "average_generation_latency_seconds": round(avg_generation_latency, 3),
                "average_critique_latency_seconds": 0.0,  # Critique latency is not tracked yet in this release.
                "average_total_pipeline_latency_seconds": round(avg_generation_latency, 3),
            }
        except Exception as exc:
            logger.error(f"Performance metrics failed: {exc}")
            return {
                "average_retrieval_latency_seconds": 0.0,
                "average_generation_latency_seconds": 0.0,
                "average_critique_latency_seconds": 0.0,
                "average_total_pipeline_latency_seconds": 0.0,
            }
    
    def get_providers_status(self) -> Dict[str, Any]:
        """Get provider status for /providers endpoint.
        
        Returns:
            Provider status response
        """
        logger.info("Provider status requested")
        start_time = time.time()
        
        try:
            priority_list = self._parse_priority_list()
            registry = self._get_provider_registry()
            
            providers = {}
            active_provider = None
            
            for provider_name in ["groq", "ollama", "openrouter"]:
                provider_info = self._check_single_provider(provider_name, registry)
                providers[provider_name] = {
                    "configured": provider_info.get("configured", False),
                    "healthy": provider_info.get("healthy", False),
                    "model": provider_info.get("model"),
                }
                
                # Track first healthy provider as active
                if active_provider is None and provider_info.get("healthy"):
                    active_provider = provider_name
            
            response = {
                "priority": priority_list,
                "active_provider": active_provider,
                "providers": providers,
            }
            
            elapsed_ms = (time.time() - start_time) * 1000
            logger.info(
                "Provider status collected",
                extra={"fields": {"elapsed_ms": round(elapsed_ms, 2)}},
            )
            
            return response
            
        except Exception as exc:
            logger.error(f"Provider status check failed: {exc}", exc_info=True)
            return {
                "priority": self._parse_priority_list(),
                "active_provider": None,
                "providers": {},
                "error": str(exc),
            }


# Global health service instance
_health_service: Optional[HealthService] = None


def get_health_service() -> HealthService:
    """Get the global health service instance.
    
    Returns:
        HealthService singleton instance
    """
    global _health_service
    if _health_service is None:
        _health_service = HealthService()
    return _health_service