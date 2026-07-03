"""Tests for FAISS index build and query operations."""
import numpy as np
import pytest
import faiss
from unittest.mock import MagicMock, patch

from retrieval.faiss_index import (
    build_index,
    faiss_lookup,
    FAISSIndexError,
    _load_index,
    _clear_index_cache,
)


@pytest.fixture(autouse=True)
def clear_index_cache():
    """Ensure the lru_cache on _load_index doesn't leak state between tests."""
    _clear_index_cache()
    yield
    _clear_index_cache()


# ---------- build_index ----------

def test_build_index_creates_file(tmp_path):
    embeddings = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype="float32")
    index_path = tmp_path / "test_index.bin"

    build_index(embeddings, str(index_path))

    assert index_path.exists()
    loaded = faiss.read_index(str(index_path))
    assert loaded.ntotal == 2
    assert loaded.d == 4


def test_build_index_rejects_1d_array(tmp_path):
    embeddings = np.array([1.0, 0.0, 0.0, 0.0], dtype="float32")
    with pytest.raises(FAISSIndexError, match="2D array"):
        build_index(embeddings, str(tmp_path / "idx.bin"))


def test_build_index_rejects_zero_dimension(tmp_path):
    embeddings = np.empty((3, 0), dtype="float32")
    with pytest.raises(FAISSIndexError, match="dimension cannot be zero"):
        build_index(embeddings, str(tmp_path / "idx.bin"))


def test_build_index_wraps_write_failure(tmp_path):
    embeddings = np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32")
    with patch("retrieval.faiss_index.faiss.write_index", side_effect=OSError("disk full")):
        with pytest.raises(FAISSIndexError, match="Failed to build FAISS index"):
            build_index(embeddings, str(tmp_path / "idx.bin"))


# ---------- faiss_lookup ----------

def test_faiss_lookup_returns_chunks():
    mock_index = MagicMock()
    mock_index.ntotal = 2
    mock_index.search.return_value = (
        np.array([[0.9, 0.5]], dtype="float32"),
        np.array([[0, 1]]),
    )

    mock_chunk_store = MagicMock()
    mock_chunk_store.get_by_indices.return_value = [
        {"id": "chunk_0", "text": "first", "metadata": {}},
        {"id": "chunk_1", "text": "second", "metadata": {}},
    ]

    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = np.array([1.0, 0.0, 0.0, 0.0], dtype="float32")

    with patch("retrieval.faiss_index._load_index", return_value=mock_index), \
         patch("retrieval.faiss_index.get_chunk_store", return_value=mock_chunk_store), \
         patch("retrieval.faiss_index.get_embedding_provider", return_value=mock_embedder):

        results = faiss_lookup("test query", top_k=2)

    assert len(results) == 2
    assert results[0]["id"] == "chunk_0"
    assert results[0]["metadata"]["_faiss_index"] == 0


def test_faiss_lookup_empty_index_returns_empty_list():
    mock_index = MagicMock()
    mock_index.ntotal = 0

    with patch("retrieval.faiss_index._load_index", return_value=mock_index), \
         patch("retrieval.faiss_index.get_embedding_provider") as mock_get_embedder:
        mock_get_embedder.return_value.embed.return_value = np.zeros(4, dtype="float32")

        results = faiss_lookup("test query", top_k=5)

    assert results == []


def test_faiss_lookup_filters_invalid_indices():
    """FAISS returns -1 for slots with no match when index has fewer than top_k vectors."""
    mock_index = MagicMock()
    mock_index.ntotal = 1
    mock_index.search.return_value = (
        np.array([[0.9, -1.0]], dtype="float32"),
        np.array([[0, -1]]),
    )

    mock_chunk_store = MagicMock()
    mock_chunk_store.get_by_indices.return_value = [{"id": "chunk_0", "text": "only", "metadata": {}}]

    mock_embedder = MagicMock()
    mock_embedder.embed.return_value = np.array([1.0, 0.0, 0.0, 0.0], dtype="float32")

    with patch("retrieval.faiss_index._load_index", return_value=mock_index), \
         patch("retrieval.faiss_index.get_chunk_store", return_value=mock_chunk_store), \
         patch("retrieval.faiss_index.get_embedding_provider", return_value=mock_embedder):

        results = faiss_lookup("test query", top_k=2)

    mock_chunk_store.get_by_indices.assert_called_once_with([0])
    assert len(results) == 1


def test_faiss_lookup_returns_empty_list_on_exception():
    """TRD 5.1: retrieval failures must return [] so the critic can FAIL against empty context,
    not raise and crash the graph."""
    with patch("retrieval.faiss_index._load_index", side_effect=FAISSIndexError("index missing")):
        results = faiss_lookup("test query", top_k=5)

    assert results == []


# ---------- _load_index / caching ----------

def test_load_index_raises_when_file_missing(tmp_path):
    with patch("retrieval.faiss_index.settings") as mock_settings:
        mock_settings.faiss_index_path = str(tmp_path / "nonexistent.bin")
        with pytest.raises(FAISSIndexError, match="Failed to load FAISS index"):
            _load_index()


def test_load_index_caches_result(tmp_path):
    embeddings = np.array([[1.0, 0.0]], dtype="float32")
    index = faiss.IndexFlatIP(2)
    index.add(embeddings)
    index_path = tmp_path / "cached_index.bin"
    faiss.write_index(index, str(index_path))

    with patch("retrieval.faiss_index.settings") as mock_settings:
        mock_settings.faiss_index_path = str(index_path)
        first = _load_index()
        second = _load_index()

    assert first is second  # same object due to lru_cache
    assert _load_index.cache_info().hits == 1