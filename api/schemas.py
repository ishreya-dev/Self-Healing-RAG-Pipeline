"""Pydantic request/response schemas for the FastAPI layer."""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from health.models import (
    DetailedHealthResponse,
    HealthResponse,
    MetricsResponse,
    ProviderHealthResponse,
    ProvidersResponse,
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's natural language question")
    max_retries: Optional[int] = Field(None, ge=0, le=5)
    critic_mode: Optional[str] = Field(None, pattern="^(strict|balanced|lenient)$")
    include_trace: bool = True


class TraceEntryResponse(BaseModel):
    cycle: int
    query_used: str
    retrieved_chunk_ids: List[str]
    retrieved_count: int
    generation_length: int
    critique_verdict: Optional[str]
    critique_reasoning: Optional[str]
    missing_information: Optional[List[str]]
    timestamp: str


class QueryResponse(BaseModel):
    answer: str
    status: str  # "GROUNDED" | "FALLBACK"
    retry_count: int
    trace: Optional[List[TraceEntryResponse]] = None
    metadata: Dict[str, Any]


__all__ = [
    "QueryRequest",
    "QueryResponse",
    "TraceEntryResponse",
    "HealthResponse",
    "DetailedHealthResponse",
    "ProviderHealthResponse",
    "ProvidersResponse",
    "MetricsResponse",
]
