"""
FAISS index build and query operations.

Per TRD Section 8.3 (FAISS Configuration) and Section 5.1 (Retriever internal logic).
Provides efficient similarity search using FAISS (Facebook AI Similarity Search).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

from config.settings import settings
from graph.state import Chunk
from retrieval.chunk_store import get_chunk_store
from retrieval.embeddings import get_embedding_provider
from observability.logger import get_logger

logger = get_logger(__name__)


class FAISSIndexError(Exception):
    """Raised when FAISS index operations fail."""
    pass


def build_index(embeddings: np.ndarray, index_path: str) -> None:
    """Build and save a FAISS index from embeddings.
    
    Args:
        embeddings: Array of embedding vectors (shape: [n_vectors, dimension])
        index_path: Path to save the FAISS index
        
    Raises:
        FAISSIndexError: If index build or save fails
        ValueError: If embeddings array is invalid
    """
    try:
        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2D array, got shape {embeddings.shape}")
        
        dimension = embeddings.shape[1]
        if dimension == 0:
            raise ValueError("Embedding dimension cannot be zero")
        
        # Use IndexFlatIP (Inner Product) for cosine similarity with normalized vectors
        index = faiss.IndexFlatIP(dimension)
        
        # Convert to float32 and add to index
        embeddings_float32 = embeddings.astype("float32")
        index.add(embeddings_float32)
        
        # Ensure parent directory exists
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Write index to disk
        faiss.write_index(index, index_path)
        
        logger.info(
            "Built FAISS index",
            extra={
                "fields": {
                    "n_vectors": index.ntotal,
                    "dimension": dimension,
                    "path": index_path,
                }
            },
        )
        
    except Exception as exc:
        logger.error(f"Failed to build FAISS index: {exc}", exc_info=True)
        raise FAISSIndexError(f"Failed to build FAISS index: {exc}") from exc


@lru_cache(maxsize=1)
def _load_index() -> faiss.Index:
    """Load and cache the FAISS index from disk.
    
    Returns:
        Loaded FAISS index
        
    Raises:
        FAISSIndexError: If index cannot be loaded
    """
    try:
        index_path = Path(settings.faiss_index_path)
        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        
        index = faiss.read_index(str(index_path))
        logger.info(f"Loaded FAISS index with {index.ntotal} vectors from {index_path}")
        return index
        
    except Exception as exc:
        logger.error(f"Failed to load FAISS index: {exc}", exc_info=True)
        raise FAISSIndexError(f"Failed to load FAISS index: {exc}") from exc


def _clear_index_cache() -> None:
    """Clear the cached FAISS index (useful for testing or index reload)."""
    _load_index.cache_clear()
    logger.debug("Cleared FAISS index cache")


def faiss_lookup(query_text: str, top_k: int = 5) -> List[Chunk]:
    """Perform FAISS similarity search for a query.
    
    Implements TRD 5.1 Retriever internal logic: embed -> FAISS search -> assemble chunks.
    
    Args:
        query_text: Query text to search for
        top_k: Number of top results to retrieve
        
    Returns:
        List of Chunk objects ordered by similarity (highest first)
        
    Note:
        Returns empty list if no chunks are retrieved (TRD 5.1 failure behavior).
        The critic will correctly FAIL against empty context.
    """
    try:
        index = _load_index()
        chunk_store = get_chunk_store()
        embedder = get_embedding_provider()
        
        # Generate query embedding
        query_vec = embedder.embed(query_text).reshape(1, -1).astype("float32")
        
        # Adjust top_k based on index size
        if index.ntotal == 0:
            logger.warning("FAISS index is empty, returning no results")
            return []
        
        top_k = max(1, min(top_k, index.ntotal))
        
        # Perform search
        distances, indices = index.search(query_vec, top_k)
        
        # Filter out invalid indices (-1 indicates no result)
        valid_indices = [int(i) for i in indices[0] if i != -1]
        
        if not valid_indices:
            logger.debug("No valid results from FAISS search")
            return []
        
        # Retrieve chunks from store
        results = chunk_store.get_by_indices(valid_indices)
        
        # Add FAISS index to metadata (descending similarity order guaranteed by FAISS IP search)
        for chunk, idx in zip(results, valid_indices):
            chunk.setdefault("metadata", {})["_faiss_index"] = idx
        
        logger.debug(
            "FAISS search completed",
            extra={
                "fields": {
                    "query_length": len(query_text),
                    "top_k": top_k,
                    "results_found": len(results),
                }
            },
        )
        
        return results
        
    except Exception as exc:
        logger.error(f"FAISS lookup failed: {exc}", exc_info=True)
        # Return empty list on failure (TRD 5.1 behavior)
        return []
