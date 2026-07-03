"""
FastAPI application entry point.

Endpoints:
  POST /query          - run the self-healing RAG graph end-to-end
  GET  /health         - liveness / readiness probe
  GET  /health/detailed - full diagnostics
  GET  /metrics        - runtime metrics
  GET  /providers      - provider status
  GET  /docs           - Swagger UI documentation
  GET  /redoc          - ReDoc documentation
"""
from typing import Any, Dict

from fastapi import FastAPI, HTTPException

from api.error_handlers import unhandled_exception_handler
from api.schemas import QueryRequest, QueryResponse
from config.settings import settings
from graph.build_graph import run_query
from health.models import (
    DetailedHealthResponse,
    HealthResponse,
    MetricsResponse,
    ProvidersResponse,
)
from observability.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Self-Healing RAG System",
    version="1.0.0",
    description="A retrieval-augmented pipeline with a critic-driven self-correction loop.",
)

app.add_exception_handler(Exception, unhandled_exception_handler)

# Global health service instance
_health_service = None


def get_health_service_dep():
    """Dependency to get health service instance."""
    global _health_service
    if _health_service is None:
        from health.service import get_health_service
        _health_service = get_health_service()
    return _health_service


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Fast health check endpoint - liveness/readiness probe.
    
    Optimized for speed (<10ms target). Only checks local resources.
    Does NOT contact external LLM providers.
    
    Returns:
        Health check response with service statuses
    """
    health_service = get_health_service_dep()
    result = health_service.check_health()
    return HealthResponse(**result)


@app.get("/health/detailed", response_model=DetailedHealthResponse)
def health_detailed() -> DetailedHealthResponse:
    """Detailed health check endpoint with full diagnostics.
    
    Checks all services including external LLM providers with lightweight
    connectivity checks. Never fails the entire endpoint if one provider fails.
    
    Returns:
        Detailed health check response with comprehensive diagnostics
    """
    health_service = get_health_service_dep()
    result = health_service.check_detailed_health()
    return DetailedHealthResponse(**result)


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    """Runtime metrics endpoint.
    
    Exposes useful runtime metrics for monitoring and observability.
    
    Returns:
        Metrics response with application, knowledge base, LLM, pipeline, and performance metrics
    """
    health_service = get_health_service_dep()
    result = health_service.get_metrics()
    return MetricsResponse(**result)


@app.get("/providers", response_model=ProvidersResponse)
def providers() -> ProvidersResponse:
    """Provider status endpoint.
    
    Returns status of all configured LLM providers including health,
    configuration, and active provider information.
    
    Returns:
        Provider status response
    """
    health_service = get_health_service_dep()
    result = health_service.get_providers_status()
    return ProvidersResponse(**result)


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """Execute a RAG query with self-healing retry logic.
    
    Args:
        request: QueryRequest containing the user's question and optional parameters
        
    Returns:
        QueryResponse with the answer, status, and optional trace
        
    Raises:
        HTTPException: If the query execution fails
    """
    logger.info(
        "Processing query request",
        extra={
            "fields": {
                "query_length": len(request.query),
                "max_retries": request.max_retries,
                "critic_mode": request.critic_mode,
                "include_trace": request.include_trace,
            }
        },
    )
    
    try:
        result: Dict[str, Any] = run_query(
            user_query=request.query,
            max_retries=request.max_retries if request.max_retries is not None else settings.max_retries,
            critic_mode=request.critic_mode or settings.critic_mode,
            include_trace=request.include_trace,
        )
        
        logger.info(
            "Query processed successfully",
            extra={"fields": {"status": result.get("status"), "retry_count": result.get("retry_count")}},
        )
        
        return QueryResponse(**result)
        
    except Exception as exc:
        logger.exception("Failed to process query", extra={"fields": {"error": str(exc)}})
        raise HTTPException(status_code=500, detail="Failed to process query") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=getattr(settings, "host", "0.0.0.0"),
        port=settings.port,
        reload=settings.debug,
    )
