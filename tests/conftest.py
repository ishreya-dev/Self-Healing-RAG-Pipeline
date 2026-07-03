"""
Shared pytest fixtures for the Self-Healing RAG Pipeline test suite.
"""
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Application / API fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    """FastAPI TestClient for API integration tests."""
    from api.main import app
    return TestClient(app)


@pytest.fixture
def temp_dir():
    """Provide a temporary directory that is cleaned up after the test."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


# ---------------------------------------------------------------------------
# FAISS / retrieval fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_faiss_index():
    """Return a mock FAISS index with a handful of pre-seeded vectors."""
    import numpy as np
    from retrieval.faiss_index import FAISSIndex

    idx = FAISSIndex(dimension=4)
    # Seed with 3 simple vectors
    vectors = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype="float32")
    idx.add(vectors, metadatas=[
        {"text": "Refunds are processed within 30 business days.", "doc_id": "doc1"},
        {"text": "Shipping takes 5-7 business days.", "doc_id": "doc2"},
        {"text": "Returns are accepted within 14 days.", "doc_id": "doc3"},
    ])
    return idx


@pytest.fixture
def empty_faiss_index():
    """Return an empty FAISS index (no vectors added)."""
    from retrieval.faiss_index import FAISSIndex
    return FAISSIndex(dimension=4)


# ---------------------------------------------------------------------------
# Embedding fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_embedding_provider():
    """Return a mock embedding provider that produces deterministic 4-d vectors."""
    provider = MagicMock()
    provider.embed.side_effect = lambda text: __import__("numpy").array(
        [0.1, 0.2, 0.3, 0.4], dtype="float32"
    )
    provider.embed_batch.side_effect = lambda texts: [
        __import__("numpy").array([0.1, 0.2, 0.3, 0.4], dtype="float32") for _ in texts
    ]
    provider.get_model_name.return_value = "mock-model"
    return provider


# ---------------------------------------------------------------------------
# LLM / provider fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm_client():
    """Return a mock LLM client whose responses can be configured per-test."""
    client = MagicMock()
    client.invoke.return_value.content = "Mocked LLM response."
    return client


@pytest.fixture
def sample_state():
    """Return a minimal graph state dict ready for node-level tests."""
    from graph.state import init_state
    state = init_state("What is the refund window?")
    state["retrieved_chunks"] = [
        {"id": "c1", "text": "Refunds are processed within 30 business days.", "metadata": {}}
    ]
    state["draft_answer"] = "Refunds are processed within 30 business days."
    return state


@pytest.fixture
def sample_documents():
    """Return a list of sample document dicts for ingestion / retrieval tests."""
    return [
        {"id": "doc1", "text": "Refunds are processed within 30 business days.", "metadata": {"source": "policy"}},
        {"id": "doc2", "text": "Shipping takes 5-7 business days.", "metadata": {"source": "policy"}},
        {"id": "doc3", "text": "Returns are accepted within 14 days of purchase.", "metadata": {"source": "policy"}},
    ]


@pytest.fixture
def mock_settings():
    """Return a mock settings object with sensible defaults."""
    settings = MagicMock()
    settings.llm_model_generator = "mock-model"
    settings.llm_model_critic = "mock-model"
    settings.llm_model_rewriter = "mock-model"
    settings.generator_temperature = 0.0
    settings.critic_temperature = 0.0
    settings.rewriter_temperature = 0.0
    settings.generator_max_tokens = 256
    settings.critic_max_tokens = 256
    settings.rewriter_max_tokens = 256
    settings.heuristic_prefilter_enabled = False
    settings.critic_mode = "balanced"
    return settings