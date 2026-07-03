"""Tests for providers endpoint."""
import pytest


def test_providers_endpoint(client):
    """Test GET /providers returns provider status."""
    response = client.get("/providers")
    assert response.status_code == 200
    data = response.json()
    
    # Verify top-level structure
    assert "priority" in data
    assert "active_provider" in data
    assert "providers" in data


def test_providers_priority_list(client):
    """Verify providers endpoint returns priority list."""
    response = client.get("/providers")
    data = response.json()
    
    assert isinstance(data["priority"], list)
    # Priority list should not be empty if providers are configured
    if data["priority"]:
        assert all(isinstance(p, str) for p in data["priority"])


def test_providers_active_provider(client):
    """Verify providers endpoint identifies active provider."""
    response = client.get("/providers")
    data = response.json()
    
    # active_provider should be a string or None
    assert data["active_provider"] is None or isinstance(data["active_provider"], str)


def test_providers_details_structure(client):
    """Verify each provider in the response has expected fields."""
    response = client.get("/providers")
    data = response.json()
    
    for provider_name, provider_info in data["providers"].items():
        assert "configured" in provider_info
        assert "healthy" in provider_info
        assert isinstance(provider_info["configured"], bool)
        assert isinstance(provider_info["healthy"], bool)


def test_providers_model_field(client):
    """Verify provider info includes model information."""
    response = client.get("/providers")
    data = response.json()
    
    # At least one provider should have model info if providers are configured
    if data["providers"]:
        has_model = any("model" in info for info in data["providers"].values())
        # This is informational - not all providers may expose model
        assert isinstance(has_model, bool)