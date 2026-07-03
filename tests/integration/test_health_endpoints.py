"""Integration tests for health endpoints."""
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture
def client():
    """Create test client for API integration tests."""
    return TestClient(app)


def test_health_endpoint_integration(client):
    """Integration test for /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    
    # Verify complete response structure
    assert "status" in data
    assert "timestamp" in data
    assert "services" in data
    assert data["status"] in ["healthy", "unhealthy"]
    
    # Verify services are present
    assert isinstance(data["services"], dict)
    assert len(data["services"]) > 0


def test_health_detailed_endpoint_integration(client):
    """Integration test for /health/detailed endpoint."""
    response = client.get("/health/detailed")
    assert response.status_code == 200
    data = response.json()
    
    # Verify detailed health structure
    assert "status" in data
    assert "timestamp" in data
    assert "services" in data
    
    # Verify FAISS service details
    if "faiss" in data["services"]:
        faiss = data["services"]["faiss"]
        assert "status" in faiss
        assert "loaded" in faiss
    
    # Verify embeddings service details
    if "embeddings" in data["services"]:
        emb = data["services"]["embeddings"]
        assert "status" in emb
        assert "model" in emb


def test_metrics_endpoint_integration(client):
    """Integration test for /metrics endpoint."""
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    
    # Verify metrics structure
    assert "timestamp" in data
    assert "application" in data
    assert "knowledge_base" in data
    assert "llm" in data
    assert "pipeline" in data
    assert "performance" in data
    
    # Verify application metrics
    app_metrics = data["application"]
    assert "uptime_seconds" in app_metrics
    assert "version" in app_metrics
    assert isinstance(app_metrics["uptime_seconds"], (int, float))


def test_providers_endpoint_integration(client):
    """Integration test for /providers endpoint."""
    response = client.get("/providers")
    assert response.status_code == 200
    data = response.json()
    
    # Verify providers structure
    assert "priority" in data
    assert "active_provider" in data
    assert "providers" in data
    
    # Verify providers dict structure
    assert isinstance(data["providers"], dict)
    for provider_name, provider_info in data["providers"].items():
        assert "configured" in provider_info
        assert "healthy" in provider_info
        assert isinstance(provider_info["configured"], bool)
        assert isinstance(provider_info["healthy"], bool)


def test_all_endpoints_accessible(client):
    """Test that all expected endpoints are accessible."""
    endpoints = [
        ("/health", "GET"),
        ("/health/detailed", "GET"),
        ("/metrics", "GET"),
        ("/providers", "GET"),
    ]
    
    for path, method in endpoints:
        if method == "GET":
            response = client.get(path)
        else:
            response = client.post(path)
        
        assert response.status_code == 200, f"Endpoint {path} returned {response.status_code}"


def test_health_endpoint_performance(client):
    """Test that health endpoint responds quickly."""
    import time
    
    start = time.time()
    response = client.get("/health")
    elapsed = (time.time() - start) * 1000
    
    assert response.status_code == 200
    assert elapsed < 100, f"Health check took {elapsed:.2f}ms, expected <100ms"