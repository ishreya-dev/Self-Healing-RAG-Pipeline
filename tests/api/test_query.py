"""Tests for query endpoint."""
import pytest


def test_query_endpoint_success(client):
    """Test POST /query with valid input returns a response."""
    response = client.post("/query", json={"query": "What is the refund policy?"})
    assert response.status_code == 200
    data = response.json()
    
    # Verify response structure
    assert "answer" in data
    assert "status" in data
    assert "retry_count" in data


def test_query_endpoint_empty_query(client):
    """Test POST /query with empty query returns validation error."""
    response = client.post("/query", json={"query": ""})
    # Should return 422 for validation error or 400 for bad request
    assert response.status_code in [400, 422]


def test_query_endpoint_missing_query_field(client):
    """Test POST /query with missing query field returns validation error."""
    response = client.post("/query", json={})
    assert response.status_code in [400, 422]


def test_query_endpoint_response_schema(client):
    """Verify query endpoint response has expected schema."""
    response = client.post("/query", json={"query": "test query"})
    assert response.status_code == 200
    data = response.json()
    
    # Check required fields
    assert "answer" in data
    assert "status" in data
    assert "retry_count" in data
    
    # Verify types
    assert isinstance(data["answer"], str)
    assert isinstance(data["status"], str)
    assert isinstance(data["retry_count"], int)
    assert data["retry_count"] >= 0


def test_query_endpoint_status_values(client):
    """Verify query endpoint returns valid status values."""
    response = client.post("/query", json={"query": "test"})
    data = response.json()
    
    valid_statuses = ["GROUNDED", "FALLBACK", "ERROR"]
    assert data["status"] in valid_statuses


def test_query_endpoint_long_query(client):
    """Test POST /query with very long query."""
    long_query = "What is the refund policy? " * 100
    response = client.post("/query", json={"query": long_query})
    # Should either succeed or return validation error
    assert response.status_code in [200, 400, 422]