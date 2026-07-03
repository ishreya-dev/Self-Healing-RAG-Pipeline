# ADR-001: Provider Registry Pattern

## Status

Accepted

## Context

The system needs to support multiple LLM providers (Groq, Ollama, OpenRouter) with the ability to:
- Add new providers without modifying existing code
- Switch providers via configuration
- Query provider capabilities
- Support provider failover

## Alternatives Considered

### 1. Hardcoded Provider Selection

**Description**: Use if/elif chains to select providers based on model names.

**Example**:
```python
if model.startswith("gpt-"):
    return OpenAIProvider()
elif model.startswith("claude-"):
    return AnthropicProvider()
```

**Trade-offs**:
- ✅ Simple to implement
- ❌ Violates Open/Closed Principle
- ❌ Requires code changes to add providers
- ❌ Difficult to test
- ❌ No runtime provider discovery

**Rejected**: Not extensible, violates SOLID principles.

### 2. Factory Pattern Only

**Description**: Use a factory function to create providers based on configuration.

**Example**:
```python
def create_provider(provider_name: str) -> LLMProvider:
    if provider_name == "groq":
        return GroqProvider()
    elif provider_name == "ollama":
        return OllamaProvider()
```

**Trade-offs**:
- ✅ Centralized provider creation
- ✅ Easy to add new providers
- ❌ No runtime provider discovery
- ❌ Factory becomes God object
- ❌ Difficult to query provider metadata
- ❌ No provider lifecycle management

**Rejected**: Too simple, lacks runtime flexibility.

### 3. Plugin Architecture

**Description**: Dynamic plugin loading with entry points.

**Example**:
```python
# setup.py
entry_points = {
    'llm.providers': [
        'groq = llm.providers.groq:GroqProvider',
    ]
}
```

**Trade-offs**:
- ✅ Highly extensible
- ✅ Dynamic plugin discovery
- ✅ No code changes for new providers
- ❌ Over-engineered for current needs
- ❌ Complex deployment
- ❌ Harder to debug
- ❌ Version compatibility issues

**Rejected**: Over-engineered, adds unnecessary complexity.

### 4. Registry Pattern (SELECTED)

**Description**: Central registry stores provider instances, supports lookup by name.

**Example**:
```python
registry = ProviderRegistry()
registry.register(GroqProvider())
registry.register(OllamaProvider())

provider = registry.get("groq")
```

**Trade-offs**:
- ✅ Clean separation of concerns
- ✅ Runtime provider discovery
- ✅ Easy to query provider metadata
- ✅ Simple to test (mock registry)
- ✅ Supports dependency injection
- ✅ Enables failover logic
- ✅ Follows Open/Closed Principle
- ⚠️ Slightly more complex than factory
- ⚠️ Requires initialization code

**Accepted**: Best balance of simplicity and extensibility.

## Decision

Use the **Registry Pattern** with the following characteristics:

1. **ProviderRegistry** stores provider instances
2. Providers register themselves during initialization
3. Registry provides lookup by name
4. Registry exposes provider metadata
5. ProviderManager uses registry for failover

## Consequences

### Positive

- **Extensibility**: New providers added in 3 steps (class, register, config)
- **Testability**: Easy to mock providers for testing
- **Observability**: Can query all registered providers
- **Flexibility**: Runtime provider discovery and capability checking
- **Maintainability**: Clear separation of concerns

### Negative

- **Initialization**: Requires explicit provider registration
- **Memory**: All providers instantiated at startup (mitigated by lazy client creation)
- **Complexity**: Additional layer of abstraction

### Mitigations

- Provider initialization is lightweight (no API calls in `__init__`)
- Clients are lazily created via `_get_client()`
- Failed provider initialization is logged but doesn't crash the system
- Registry is simple (~100 lines of code)

## Implementation

```python
class ProviderRegistry:
    def register(self, provider: LLMProvider) -> None:
        """Register a provider instance."""
        pass
    
    def get(self, name: str) -> LLMProvider:
        """Get provider by name."""
        pass
    
    def available_providers(self) -> List[str]:
        """List all registered providers."""
        pass
```

## Related Decisions

- ADR-002: Provider Failover Strategy
- ADR-003: Local Embeddings

## References

- Design Patterns: Elements of Reusable Object-Oriented Software (Gamma et al.)
- Python Registry Pattern: https://python-patterns.guide/