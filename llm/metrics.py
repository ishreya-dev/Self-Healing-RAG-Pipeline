"""
Lightweight metrics collection for LLM providers.

Tracks provider performance and usage for observability.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ProviderMetrics:
    """Metrics for a single provider."""
    name: str
    success_count: int = 0
    failure_count: int = 0
    total_latency: float = 0.0
    total_tokens: int = 0
    retry_count: int = 0
    fallback_count: int = 0
    last_used: Optional[float] = None
    
    def record_success(self, latency: float, tokens: Optional[int] = None) -> None:
        """Record a successful request.
        
        Args:
            latency: Request latency in seconds
            tokens: Total tokens used (if available)
        """
        self.success_count += 1
        self.total_latency += latency
        self.last_used = time.time()
        if tokens:
            self.total_tokens += tokens
    
    def record_failure(self) -> None:
        """Record a failed request."""
        self.failure_count += 1
        self.last_used = time.time()
    
    def record_retry(self) -> None:
        """Record a retry attempt."""
        self.retry_count += 1
    
    def record_fallback(self) -> None:
        """Record a fallback to this provider."""
        self.fallback_count += 1
    
    @property
    def average_latency(self) -> float:
        """Calculate average latency in seconds.
        
        Returns:
            Average latency or 0.0 if no successful requests
        """
        if self.success_count == 0:
            return 0.0
        return self.total_latency / self.success_count
    
    @property
    def success_rate(self) -> float:
        """Calculate success rate as a percentage.
        
        Returns:
            Success rate (0.0 to 100.0) or 0.0 if no requests
        """
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.0
        return (self.success_count / total) * 100.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary.
        
        Returns:
            Dictionary with all metrics
        """
        return {
            "name": self.name,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "total_latency": round(self.total_latency, 3),
            "average_latency": round(self.average_latency, 3),
            "total_tokens": self.total_tokens,
            "retry_count": self.retry_count,
            "fallback_count": self.fallback_count,
            "success_rate": round(self.success_rate, 2),
            "last_used": self.last_used,
        }


class MetricsCollector:
    """Collects and manages metrics for all providers.
    
    Provides a centralized place to track provider performance.
    """
    
    def __init__(self):
        """Initialize metrics collector."""
        self._metrics: Dict[str, ProviderMetrics] = {}
    
    def get_or_create(self, provider_name: str) -> ProviderMetrics:
        """Get or create metrics for a provider.
        
        Args:
            provider_name: Provider name
            
        Returns:
            ProviderMetrics instance
        """
        if provider_name not in self._metrics:
            self._metrics[provider_name] = ProviderMetrics(name=provider_name)
        return self._metrics[provider_name]
    
    def record_success(self, provider_name: str, latency: float, tokens: Optional[int] = None) -> None:
        """Record a successful request.
        
        Args:
            provider_name: Provider name
            latency: Request latency in seconds
            tokens: Total tokens used (if available)
        """
        metrics = self.get_or_create(provider_name)
        metrics.record_success(latency, tokens)
    
    def record_failure(self, provider_name: str) -> None:
        """Record a failed request.
        
        Args:
            provider_name: Provider name
        """
        metrics = self.get_or_create(provider_name)
        metrics.record_failure()
    
    def record_retry(self, provider_name: str) -> None:
        """Record a retry attempt.
        
        Args:
            provider_name: Provider name
        """
        metrics = self.get_or_create(provider_name)
        metrics.record_retry()
    
    def record_fallback(self, provider_name: str) -> None:
        """Record a fallback to this provider.
        
        Args:
            provider_name: Provider name
        """
        metrics = self.get_or_create(provider_name)
        metrics.record_fallback()
    
    def get_metrics(self, provider_name: str) -> Dict[str, Any]:
        """Get metrics for a specific provider.
        
        Args:
            provider_name: Provider name
            
        Returns:
            Dictionary with provider metrics
        """
        metrics = self.get_or_create(provider_name)
        return metrics.to_dict()
    
    def get_all_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Get metrics for all providers.
        
        Returns:
            Dictionary mapping provider names to their metrics
        """
        return {name: metrics.to_dict() for name, metrics in self._metrics.items()}
    
    def reset(self, provider_name: Optional[str] = None) -> None:
        """Reset metrics.
        
        Args:
            provider_name: Provider name to reset (all if None)
        """
        if provider_name:
            if provider_name in self._metrics:
                self._metrics[provider_name] = ProviderMetrics(name=provider_name)
        else:
            self._metrics.clear()


# Global metrics collector instance
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get the global metrics collector instance.
    
    Returns:
        MetricsCollector singleton instance
    """
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector