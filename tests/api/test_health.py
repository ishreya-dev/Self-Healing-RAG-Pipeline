"""Tests for health endpoints."""
import pytest
from fastapi.testclient import TestClient


def test_health_endpoint(client):
    """Test GET /health returns healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] in ["healthy", "unhealthy"]
    assert "timestamp" in data
    assert "services" in data


def test_health_detailed_endpoint(client):
    """Test GET /health/detailed returns detailed service status."""
    response = client.get("/health/detailed")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "timestamp" in data
    assert "services" in data
    # Verify expected service keys are present
    assert "faiss" in data["services"]
    assert "embeddings" in data["services"]


def test_health_response_schema(client):
    """Verify health endpoint response schema matches expected structure."""
    response = client.get("/health")
    data = response.json()
    
    # Validate top-level keys
    assert set(data.keys()) >= {"status", "timestamp", "services"}
    
    # Validate services structure
    assert isinstance(data["services"], dict)
    for service_name, service_info in data["services"].items():
        if isinstance(service_info, dict):
            assert "status" in service_info
            assert service_info["status"] in ["healthy", "unhealthy", "unknown"]
        else:
            assert service_info in ["healthy", "unhealthy", "unknown"]


def test_health_detailed_faiss_info(client):
    """Verify FAISS service information in detailed health."""
    response = client.get("/health/detailed")
    data = response.json()
    
    if "faiss" in data["services"]:
        faiss_info = data["services"]["faiss"]
        assert "status" in faiss_info
        assert "loaded" in faiss_info


def test_health_detailed_embeddings_info(client):
    """Verify embeddings service information in detailed health."""
    response = client.get("/health/detailed")
    data = response.json()
    
    if "embeddings" in data["services"]:
        emb_info = data["services"]["embeddings"]
        assert "status" in emb_info
        assert "model" in emb_info