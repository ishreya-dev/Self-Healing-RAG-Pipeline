"""Pydantic models for health and diagnostics endpoints."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ServiceHealth(BaseModel):
    """Health status for a single service."""

    status: str = Field(..., description="Service health status (healthy/unhealthy)")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional service details")


class HealthResponse(BaseModel):
    """Fast liveness/readiness probe response."""

    status: str = Field(..., description="Overall system status")
    timestamp: str = Field(..., description="ISO timestamp of health check")
    version: str = Field(..., description="Application version")
    services: Dict[str, Any] = Field(..., description="Service health statuses")


class DetailedHealthResponse(BaseModel):
    """Full diagnostics response with detailed information."""

    status: str = Field(..., description="Overall system status")
    timestamp: str = Field(..., description="ISO timestamp of health check")
    services: Dict[str, Any] = Field(..., description="Detailed service information")


class ProviderHealthResponse(BaseModel):
    """Health status for a single LLM provider."""

    configured: bool = Field(..., description="Whether provider is configured")
    healthy: bool = Field(..., description="Whether provider is currently healthy")
    model: Optional[str] = Field(None, description="Model being used by provider")
    error: Optional[str] = Field(None, description="Error message if unhealthy")


class ProvidersResponse(BaseModel):
    """Provider status response."""

    priority: List[str] = Field(..., description="Provider priority list")
    active_provider: Optional[str] = Field(None, description="Currently active provider")
    providers: Dict[str, ProviderHealthResponse] = Field(
        ..., description="Provider health statuses"
    )


class MetricsResponse(BaseModel):
    """Runtime metrics response."""

    timestamp: str = Field(..., description="ISO timestamp of metrics collection")
    application: Dict[str, Any] = Field(..., description="Application-level metrics")
    knowledge_base: Dict[str, Any] = Field(..., description="Knowledge base metrics")
    llm: Dict[str, Any] = Field(..., description="LLM provider metrics")
    pipeline: Dict[str, Any] = Field(..., description="Pipeline performance metrics")
    performance: Dict[str, Any] = Field(..., description="Performance metrics")