# Health and Diagnostics Implementation

## Overview

A comprehensive health and diagnostics system has been implemented for the Self-Healing RAG pipeline. The implementation is modular, production-oriented, and follows best practices.

## Architecture

### Module Structure

```
health/
├── __init__.py          # Module exports
├── models.py            # Pydantic response models
└── service.py           # HealthService business logic
```

### Key Design Principles

- **Separation of Concerns**: Business logic lives in `health/service.py`, not in FastAPI route handlers
- **Singleton Pattern**: `HealthService` uses singleton pattern for efficient resource usage
- **Error Isolation**: Provider failures never crash the entire endpoint
- **Performance**: `/health` endpoint optimized for <10ms response time
- **Extensibility**: Easy to add new providers and monitoring capabilities

## Endpoints

### 1. GET /health (Liveness/Readiness Probe)

**Purpose**: Fast health check for load balancers and orchestration systems

**Response Time**: <10ms (achieved: 5.83ms)

**Checks**: 
- FAISS index status (local resource only)
- Embedding provider status (local resource only)
- Does NOT contact external LLM providers

**Example Response**:
```json
{
  "status": "healthy",
  "timestamp": "2026-07-03T13:33:05.938+00:00",
  "version": "1.0.0",
  "services": {
    "api": "healthy",
    "faiss": {
      "status": "healthy",
      "index_loaded": true
    },
    "embeddings": {
      "provider": "local",
      "model": "BAAI/bge-small-en-v1.5",
      "status": "healthy"
    }
  }
}
```

### 2. GET /health/detailed (Full Diagnostics)

**Purpose**: Comprehensive diagnostics for monitoring and debugging

**Checks**:
- FAISS index (detailed info: vectors, dimension, path)
- Embedding provider (provider type, model, loaded status)
- LLM providers (all configured providers with lightweight health checks)
- Knowledge base (indexed documents, chunks)
- Configuration (embedding provider, LLM priority, etc.)

**Example Response**:
```json
{
  "status": "healthy",
  "timestamp": "2026-07-03T13:33:05.938+00:00",
  "services": {
    "faiss": {
      "status": "healthy",
      "loaded": true,
      "vectors": 1,
      "dimension": 384,
      "path": "data/faiss_index.bin"
    },
    "embeddings": {
      "status": "healthy",
      "provider": "local",
      "model": "BAAI/bge-small-en-v1.5",
      "loaded": true
    },
    "llm": {
      "status": "healthy",
      "priority": ["groq", "ollama", "openrouter"],
      "active_provider": "groq",
      "providers": {
        "groq": {
          "configured": true,
          "healthy": true,
          "model": "llama-3.3-70b-versatile"
        },
        "ollama": {
          "configured": true,
          "healthy": true,
          "model": "qwen3:8b"
        },
        "openrouter": {
          "configured": true,
          "healthy": true,
          "model": "qwen/qwen3-next-80b-a3b-instruct:free"
        }
      }
    },
    "knowledge_base": {
      "status": "healthy",
      "indexed_documents": 1,
      "indexed_chunks": 1,
      "chunk_store_path": "data/chunk_store.pkl"
    },
    "configuration": {
      "embedding_provider": "local",
      "embedding_model": "BAAI/bge-small-en-v1.5",
      "llm_priority": ["groq", "ollama", "openrouter"],
      "max_retries": 2,
      "critic_mode": "balanced",
      "top_k": 5
    }
  }
}
```

### 3. GET /metrics (Runtime Metrics)

**Purpose**: Expose runtime metrics for monitoring and observability

**Metrics Collected**:
- **Application**: uptime, version
- **Knowledge Base**: indexed documents, chunks, embedding dimension
- **LLM**: configured providers, priority, provider-specific metrics
- **Pipeline**: total requests, successful responses, retries, fallbacks
- **Performance**: average latencies (retrieval, generation, critique, total)

**Example Response**:
```json
{
  "timestamp": "2026-07-03T13:33:30.176012+00:00",
  "application": {
    "uptime_seconds": 17.77,
    "version": "1.0.0"
  },
  "knowledge_base": {
    "indexed_documents": 1,
    "indexed_chunks": 1,
    "embedding_dimension": 384
  },
  "llm": {
    "configured_providers": ["groq", "ollama", "openrouter"],
    "provider_priority": ["groq", "ollama", "openrouter"],
    "provider_metrics": {}
  },
  "pipeline": {
    "total_requests_handled": 0,
    "successful_responses": 0,
    "retries": 0,
    "fallback_responses": 0
  },
  "performance": {
    "average_retrieval_latency_seconds": 0.0,
    "average_generation_latency_seconds": 0.0,
    "average_critique_latency_seconds": 0.0,
    "average_total_pipeline_latency_seconds": 0.0
  }
}
```

### 4. GET /providers (Provider Status)

**Purpose**: Quick overview of LLM provider status

**Example Response**:
```json
{
  "priority": ["groq", "ollama", "openrouter"],
  "active_provider": "groq",
  "providers": {
    "groq": {
      "configured": true,
      "healthy": true,
      "model": "llama-3.3-70b-versatile"
    },
    "ollama": {
      "configured": true,
      "healthy": true,
      "model": "qwen3:8b"
    },
    "openrouter": {
      "configured": true,
      "healthy": true,
      "model": "qwen/qwen3-next-80b-a3b-instruct:free"
    }
  }
}
```

## Implementation Details

### HealthService Class

The `HealthService` class provides:

1. **check_health()**: Fast health check (<10ms target)
   - Only checks local resources
   - No external API calls
   - Optimized for speed

2. **check_detailed_health()**: Comprehensive diagnostics
   - Checks all services
   - Lightweight provider health checks
   - Never fails entirely if one provider fails
   - Continues checking remaining providers

3. **get_metrics()**: Runtime metrics collection
   - Reuses existing `MetricsCollector` from `llm/metrics.py`
   - Aggregates metrics across all providers
   - Includes application and knowledge base metrics

4. **get_providers_status()**: Provider status overview
   - Shows configured providers
   - Health status for each provider
   - Active provider identification

### Error Handling

- **Provider Isolation**: If one provider fails, only that provider is marked unhealthy
- **Graceful Degradation**: Endpoint always returns diagnostics for every service
- **Exception Safety**: All checks wrapped in try-except blocks
- **Logging**: Structured logs for all errors without noisy field-level logging

### Logging

Structured logs added for:
- `"Health check started"` - with status and elapsed_ms
- `"Health check completed"` - with status and elapsed_ms
- `"Detailed diagnostics requested"` - with status and elapsed_ms
- `"Detailed diagnostics completed"` - with status and elapsed_ms
- `"Metrics requested"` - with elapsed_ms
- `"Metrics collected"` - with elapsed_ms
- `"Provider status requested"` - with elapsed_ms
- `"Provider status collected"` - with elapsed_ms
- `"Provider {name} health check failed"` - for unavailable providers

## Validation Results

All validation tests passed:

✓ /health responds in under 10ms (5.83ms)
✓ /health/detailed returns complete diagnostics
✓ /metrics returns runtime metrics
✓ /providers returns provider status
✓ External provider failures do not crash the endpoint
✓ Structured logs are generated
✓ Existing API behavior remains unchanged

## Code Quality

- **Type Hints**: All methods have complete type annotations
- **Pydantic Models**: All responses validated with Pydantic
- **Dependency Injection**: HealthService injected via dependency pattern
- **Reusable Helpers**: Common functionality extracted to helper methods
- **No Duplication**: Logic reused across endpoints
- **Documentation**: Comprehensive docstrings for all methods

## Integration

The health module integrates with existing services:

- **FAISS**: Uses `_load_index()` from `retrieval/faiss_index.py`
- **Embeddings**: Uses `get_embedding_provider()` from `retrieval/embeddings.py`
- **LLM**: Uses `ProviderManager` and `ProviderRegistry` from `llm/`
- **Metrics**: Reuses `MetricsCollector` from `llm/metrics.py`
- **Settings**: Uses configuration from `config/settings.py`
- **Logging**: Uses structured logging from `observability/logger.py`

## Future Extensions

Easy to extend with:
- New health check methods for additional services
- Additional metrics categories
- Custom health check plugins
- Health check history/trending
- Alerting thresholds
- Integration with monitoring systems (Prometheus, Datadog, etc.)

## Files Modified

1. `health/__init__.py` - New module initialization
2. `health/models.py` - Pydantic response models
3. `health/service.py` - HealthService implementation
4. `api/main.py` - Added 4 new endpoints
5. `api/schemas.py` - Added new response models
6. `test_health_endpoints.py` - Validation test suite

## Backward Compatibility

- Existing `/health` endpoint behavior preserved
- Existing `/query` endpoint unchanged
- No breaking changes to existing APIs
- Old `HealthResponse` schema extended with new fields