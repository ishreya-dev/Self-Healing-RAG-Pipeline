# ADR-002: Provider Failover Strategy

## Status

Accepted

## Context

LLM providers can fail due to various reasons:
- Rate limiting (429 errors)
- Service outages (5xx errors)
- Network issues (timeouts, connection errors)
- Provider-specific issues

Single-provider dependency creates a critical point of failure. The system needs resilience against provider failures.

## Alternatives Considered

### 1. No Failover (Single Provider)

**Description**: Use a single provider, fail completely on errors.

**Trade-offs**:
- ✅ Simple implementation
- ✅ No additional complexity
- ✅ Predictable behavior
- ❌ Single point of failure
- ❌ No resilience
- ❌ Provider downtime = system downtime
- ❌ Rate limits halt the system

**Rejected**: Unacceptable reliability for production systems.

### 2. Retry Same Provider

**Description**: Retry the same provider multiple times before failing.

**Trade-offs**:
- ✅ Simple to implement
- ✅ Handles transient errors
- ❌ Doesn't help with provider outages
- ❌ Wastes time during extended outages
- ❌ Rate limits persist across retries
- ❌ No diversity in provider selection

**Rejected**: Insufficient resilience, doesn't solve provider outages.

### 3. Load Balancing (Round Robin)

**Description**: Distribute requests across providers in round-robin fashion.

**Trade-offs**:
- ✅ Even distribution of load
- ✅ Good for scaling
- ❌ Complex state management
- ❌ Doesn't prioritize by reliability
- ❌ May send requests to failing providers
- ❌ Overhead of tracking state

**Rejected**: Too complex, doesn't align with priority-based selection.

### 4. Configurable Priority with Failover (SELECTED)

**Description**: Try providers in priority order, failover on retryable errors.

**Example**:
```python
priority = ["groq", "ollama", "openrouter"]

for provider_name in priority:
    try:
        return provider.generate(request)
    except retryable_error:
        log and continue
    except non_retryable_error:
        raise immediately
```

**Trade-offs**:
- ✅ Simple and predictable
- ✅ Configurable via environment variables
- ✅ Automatic failover on retryable errors
- ✅ Stops on non-retryable errors (auth, validation)
- ✅ No state management
- ✅ Easy to understand and debug
- ⚠️ Linear failover (not parallel)
- ⚠️ Adds latency on failover

**Accepted**: Best balance of simplicity and resilience.

## Decision

Use **Configurable Priority with Failover** with the following characteristics:

1. **Priority List**: Configurable via `LLM_PRIORITY` environment variable
2. **Retryable Errors**: 429, 5xx, timeouts, network errors
3. **Non-Retryable Errors**: 401, 403, 400, validation errors
4. **Failover Logic**: Try next provider on retryable errors
5. **Logging**: Structured logs for each provider attempt

## Retryable vs Non-Retryable Errors

### Retryable (Trigger Failover)

These errors indicate temporary issues that may resolve on the next provider:

- **429 Rate Limit**: Provider is rate-limited, try another
- **5xx Server Errors**: Provider has server issues, try another
- **Timeouts**: Network or provider is slow, try another
- **Connection Errors**: Network issues, try another
- **Service Unavailable**: Provider is down, try another

**Rationale**: These are typically temporary or provider-specific. Switching providers has a high chance of success.

### Non-Retryable (Stop Immediately)

These errors indicate issues that won't be solved by switching providers:

- **401/403 Authentication**: API key is invalid, all providers would fail
- **400 Validation**: Request is malformed, retrying won't help
- **Invalid Model**: Model doesn't exist, switching won't help
- **Context Length Exceeded**: Prompt is too long, retrying won't help

**Rationale**: These are application-level errors. Retrying with another provider would fail identically.

## Consequences

### Positive

- **Resilience**: System continues operating despite provider failures
- **Flexibility**: Priority order configurable per environment
- **Observability**: Clear logs show which provider succeeded/failed
- **Performance**: Fast failover without waiting for timeouts
- **Cost Control**: Can prioritize cheaper providers first

### Negative

- **Latency**: Failover adds latency (typically 1-3 seconds)
- **Complexity**: Additional error handling logic
- **Testing**: Need to test failover scenarios
- **Monitoring**: Need to track failover frequency

### Mitigations

- Failover is rare in normal operation (only during outages)
- Latency is acceptable compared to complete failure
- Error classification is centralized and well-tested
- Metrics track failover frequency for monitoring

## Implementation

```python
class ProviderManager:
    def _is_retryable_error(self, exc: ProviderError) -> bool:
        """Determine if error should trigger failover."""
        retryable = (
            ProviderRateLimitError,
            ProviderTimeoutError,
            ProviderUnavailableError,
            ProviderResponseError,
        )
        return isinstance(exc, retryable)
    
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate with automatic failover."""
        for provider_name in self._priority_list:
            try:
                provider = self._registry.get(provider_name)
                return provider.generate(request)
            except ProviderError as exc:
                if self._is_retryable_error(exc):
                    log and continue
                else:
                    raise
        raise NoAvailableProviderError()
```

## Configuration

```bash
# Priority order (comma-separated)
LLM_PRIORITY=groq,ollama,openrouter

# Examples:
# Cost-optimized: groq,openrouter (cheapest first)
# Privacy-focused: ollama (local only)
# Quality-first: openrouter,groq (best models first)
```

## Monitoring

Track failover metrics:

```python
{
  "groq": {
    "success_count": 150,
    "failure_count": 2,
    "fallback_count": 0
  },
  "ollama": {
    "success_count": 3,
    "failure_count": 0,
    "fallback_count": 2  # Used as fallback from groq
  }
}
```

## Related Decisions

- ADR-001: Provider Registry Pattern
- ADR-003: Local Embeddings

## References

- Circuit Breaker Pattern: https://martinfowler.com/bliki/CircuitBreaker.html
- Retry Pattern: https://docs.microsoft.com/en-us/azure/architecture/patterns/retry