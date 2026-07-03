"""Tests for metrics endpoint."""
import pytest


def test_metrics_endpoint(client):
    """Test GET /metrics returns metrics data."""
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    
    # Verify top-level structure
    assert "timestamp" in data
    assert "application" in data
    assert "knowledge_base" in data
    assert "llm" in data
    assert "pipeline" in data
    assert "performance" in data


def test_metrics_application_info(client):
    """Verify application metrics are present."""
    response = client.get("/metrics")
    data = response.json()
    
    app_metrics = data["application"]
    assert "uptime_seconds" in app_metrics
    assert "version" in app_metrics


def test_metrics_knowledge_base_info(client):
    """Verify knowledge base metrics are present."""
    response = client.get("/metrics")
    data = response.json()
    
    kb_metrics = data["knowledge_base"]
    assert "indexed_chunks" in kb_metrics
    assert isinstance(kb_metrics["indexed_chunks"], int)


def test_metrics_llm_info(client):
    """Verify LLM metrics are present."""
    response = client.get("/metrics")
    data = response.json()
    
    llm_metrics = data["llm"]
    assert "configured_providers" in llm_metrics
    assert isinstance(llm_metrics["configured_providers"], list)


def test_metrics_pipeline_info(client):
    """Verify pipeline metrics are present."""
    response = client.get("/metrics")
    data = response.json()
    
    pipeline_metrics = data["pipeline"]
    assert "total_requests_handled" in pipeline_metrics
    assert isinstance(pipeline_metrics["total_requests_handled"], int)