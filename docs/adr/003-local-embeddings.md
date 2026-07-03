# ADR-003: Local Embeddings with SentenceTransformer

## Status

Accepted

## Context

The system requires embedding generation for semantic search and similarity calculations. The original implementation supported multiple backends:
- OpenAI embeddings (paid, API-dependent)
- OpenRouter embeddings (paid, API-dependent)
- Local embeddings (free, offline-capable)

The system needs to balance cost, reliability, performance, and operational simplicity.

## Alternatives Considered

### 1. Cloud-Only Embeddings (OpenAI/OpenRouter)

**Description**: Use only cloud-based embedding APIs.

**Trade-offs**:
- ✅ No local resource usage
- ✅ Always up-to-date models
- ✅ No download time
- ❌ API costs ($0.0001-0.0002 per 1K tokens)
- ❌ Rate limits
- ❌ Network dependency
- ❌ Privacy concerns (data sent to third parties)
- ❌ Ongoing operational cost

**Rejected**: High ongoing costs, rate limits, and network dependency.

### 2. Hybrid Approach (Cloud + Local Fallback)

**Description**: Use cloud embeddings primarily, fall back to local on failures.

**Trade-offs**:
- ✅ Best of both worlds
- ✅ Fallback capability
- ❌ Complex logic
- ❌ Inconsistent results between providers
- ❌ Still has rate limits and costs
- ❌ More code to maintain

**Rejected**: Unnecessary complexity for current needs.

### 3. Local-Only Embeddings (SELECTED)

**Description**: Use SentenceTransformer models loaded locally.

**Example**:
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
embedding = model.encode("text to embed")
```

**Trade-offs**:
- ✅ No API costs (free after initial download)
- ✅ No rate limits
- ✅ Offline capability
- ✅ Deterministic results
- ✅ Fast repeated inference (no network)
- ✅ Privacy (data never leaves machine)
- ✅ Simple deployment
- ⚠️ One-time download (~100MB for BGE-small)
- ⚠️ Local memory usage (~500MB for BGE-small)
- ⚠️ Model updates require manual intervention

**Accepted**: Best balance of cost, reliability, and simplicity.

## Decision

Use **Local-Only Embeddings** with SentenceTransformer:

1. **Model**: BAAI/bge-small-en-v1.5 (default)
2. **Loading**: Singleton pattern, loaded once at first use
3. **Normalization**: Built-in via `normalize_embeddings=True`
4. **Format**: Float32 numpy arrays
5. **Provider**: Configurable via `EMBEDDING_PROVIDER` (future-proofing)

## Advantages

### 1. No Rate Limits

Cloud APIs enforce rate limits (e.g., OpenAI: 3,000 RPM for embeddings). Local inference has no such constraints.

**Impact**: Unlimited embedding generation, no throttling during batch processing.

### 2. Deterministic Results

Same input → same output every time.

**Impact**: Reproducible search results, easier debugging, consistent behavior.

### 3. Lower Cost

- **OpenAI text-embedding-3-small**: $0.00002 per 1K tokens
- **Local BGE-small**: $0 after download

**Impact**: For 1M documents (~100 tokens each), savings = ~$2,000/month.

### 4. Offline Capability

No network required for embedding generation.

**Impact**: Works in air-gapped environments, no downtime during network outages.

### 5. Faster Repeated Inference

- **Cloud**: ~50-100ms per request (network + API)
- **Local**: ~5-10ms per request (after warm-up)

**Impact**: 5-10x faster for batch operations.

### 6. Privacy

Data never leaves the machine.

**Impact**: Complies with data residency requirements, no third-party data sharing.

## Trade-offs

### 1. Local Memory Usage

**BGE-small-en-v1.5**: ~500MB RAM when loaded.

**Mitigation**: 
- Model is loaded once and reused
- Modern servers have 8-32GB RAM
- Acceptable for production deployments

### 2. Initial Download Size

**BGE-small-en-v1.5**: ~100MB download on first use.

**Mitigation**:
- Downloaded once, cached by SentenceTransformer
- Can be pre-downloaded in Docker build
- One-time cost

### 3. Model Updates

Manual intervention required to update models.

**Mitigation**:
- Models are stable (BGE-small hasn't changed in 12+ months)
- Updates are infrequent
- Can be automated via CI/CD if needed

### 4. CPU/GPU Usage

Embedding generation uses CPU/GPU resources.

**Mitigation**:
- BGE-small is optimized for CPU
- Batch processing amortizes cost
- Modern CPUs handle 100+ embeddings/second

## Performance Characteristics

### Latency

| Operation | Cloud (OpenAI) | Local (BGE-small) |
|-----------|---------------|-------------------|
| Single text | 50-100ms | 5-10ms |
| Batch (100 texts) | 500-1000ms | 50-100ms |
| Cold start | N/A | ~2s (model load) |

### Throughput

| Scenario | Cloud (RPM limited) | Local (CPU) | Local (GPU) |
|----------|---------------------|-------------|--------------|
| Requests/minute | 3,000 | Unlimited | Unlimited |
| Texts/second | 50 | 100-200 | 500-1000 |

### Cost

| Scenario | Cloud (1M embeddings) | Local |
|----------|----------------------|-------|
| Cost | ~$20 | $0 |
| Ongoing | Yes | No |

## Implementation

```python
class LocalEmbeddingProvider:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None
    
    def _get_model(self):
        """Lazy-load model (singleton pattern)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    def embed(self, text: str) -> np.ndarray:
        """Generate embedding for single text."""
        model = self._get_model()
        vec = model.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype="float32")
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for batch of texts."""
        model = self._get_model()
        vecs = model.encode(texts, normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32")
```

## Configuration

```bash
# Use local embeddings (default)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_MODEL_LOCAL=true
```

## Monitoring

Track embedding performance:

```python
{
  "provider": "local",
  "model": "BAAI/bge-small-en-v1.5",
  "total_embeddings": 15000,
  "avg_latency_ms": 8.5,
  "model_loaded": true,
  "memory_usage_mb": 512
}
```

## When to Reconsider

Revisit this decision if:
- Model size becomes prohibitive (>2GB)
- Need for state-of-the-art embeddings (BGE-large, OpenAI)
- Multi-region deployment with shared embeddings
- Cost of local compute exceeds cloud costs

## Related Decisions

- ADR-001: Provider Registry Pattern
- ADR-002: Provider Failover Strategy

## References

- SentenceTransformer: https://www.sbert.net/
- BGE Embeddings: https://huggingface.co/BAAI/bge-small-en-v1.5
- Embedding Benchmarks: https://huggingface.co/spaces/mteb/leaderboard