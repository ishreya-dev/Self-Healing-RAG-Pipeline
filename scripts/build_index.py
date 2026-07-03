"""
Build FAISS index and chunk store from ingested document chunks.

Per TRD Section 8.3. Loads pickled chunks, generates embeddings, builds FAISS index,
and saves the chunk store for use by the RAG pipeline.

Usage:
    python -m scripts.build_index --chunks data/raw_chunks.pkl
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import List

import numpy as np

from config.settings import settings
from graph.state import Chunk
from observability.logger import get_logger
from retrieval.chunk_store import ChunkStore, ChunkStoreError
from retrieval.embeddings import get_embedding_provider
from retrieval.faiss_index import build_index, FAISSIndexError

logger = get_logger(__name__)


class IndexBuildError(Exception):
    """Raised when index building fails."""
    pass


def load_chunks(chunks_path: str) -> List[Chunk]:
    """Load chunks from a pickle file.
    
    Args:
        chunks_path: Path to the pickle file containing chunks
        
    Returns:
        List of Chunk objects
        
    Raises:
        IndexBuildError: If loading fails
    """
    try:
        path = Path(chunks_path)
        if not path.exists():
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
        
        with open(path, "rb") as f:
            chunks = pickle.load(f)
        
        if not isinstance(chunks, list):
            raise ValueError(f"Expected list of chunks, got {type(chunks)}")
        
        logger.info(f"Loaded {len(chunks)} chunks from {chunks_path}")
        return chunks
        
    except Exception as exc:
        logger.error(f"Failed to load chunks: {exc}", exc_info=True)
        raise IndexBuildError(f"Failed to load chunks: {exc}") from exc


def build_embeddings(chunks: List[Chunk]) -> np.ndarray:
    """Generate embeddings for all chunks.
    
    Args:
        chunks: List of Chunk objects
        
    Returns:
        Array of embedding vectors
        
    Raises:
        IndexBuildError: If embedding generation fails
    """
    try:
        embedder = get_embedding_provider()
        texts = [c["text"] for c in chunks]
        
        logger.info(
            f"Generating embeddings for {len(texts)} chunks",
            extra={"fields": {"model": embedder.model_name, "chunks_count": len(texts)}},
        )
        
        embeddings = embedder.embed_batch(texts)
        
        # Ensure numpy array with correct dtype
        embeddings_array = np.asarray(embeddings, dtype="float32")
        
        logger.info(
            "Embeddings generated",
            extra={
                "fields": {
                    "shape": list(embeddings_array.shape),
                    "model": embedder.model_name,
                }
            },
        )
        
        return embeddings_array
        
    except Exception as exc:
        logger.error(f"Failed to generate embeddings: {exc}", exc_info=True)
        raise IndexBuildError(f"Failed to generate embeddings: {exc}") from exc


def save_chunk_store(chunks: List[Chunk], chunk_store_path: str) -> None:
    """Save chunks to the chunk store.
    
    Args:
        chunks: List of Chunk objects to save
        chunk_store_path: Path to save the chunk store
        
    Raises:
        IndexBuildError: If saving fails
    """
    try:
        store = ChunkStore(chunk_store_path)
        store.save(chunks)
        logger.info(f"Saved chunk store to {chunk_store_path}")
        
    except ChunkStoreError as exc:
        logger.error(f"Failed to save chunk store: {exc}", exc_info=True)
        raise IndexBuildError(f"Failed to save chunk store: {exc}") from exc


def main() -> None:
    """Main entry point for index building."""
    parser = argparse.ArgumentParser(
        description="Build FAISS index and chunk store from ingested chunks"
    )
    parser.add_argument(
        "--chunks",
        default="data/raw_chunks.pkl",
        help="Path to pickled chunks file",
    )
    parser.add_argument(
        "--index_path",
        default=settings.faiss_index_path,
        help="Path to save FAISS index",
    )
    parser.add_argument(
        "--chunk_store_path",
        default=settings.chunk_store_path,
        help="Path to save chunk store",
    )
    args = parser.parse_args()

    try:
        logger.info("Starting index build process")
        
        # Load chunks
        chunks = load_chunks(args.chunks)
        
        if not chunks:
            logger.warning("No chunks to process, exiting")
            return
        
        # Generate embeddings
        embeddings = build_embeddings(chunks)
        
        # Build FAISS index
        logger.info("Building FAISS index")
        build_index(embeddings, args.index_path)
        
        # Save chunk store
        save_chunk_store(chunks, args.chunk_store_path)
        
        logger.info(
            "Index build completed successfully",
            extra={
                "fields": {
                    "chunks_count": len(chunks),
                    "index_path": args.index_path,
                    "chunk_store_path": args.chunk_store_path,
                }
            },
        )
        
        print(f"✓ Index built: {args.index_path}")
        print(f"✓ Chunk store: {args.chunk_store_path}")
        print(f"✓ Total chunks: {len(chunks)}")
        
    except IndexBuildError as exc:
        logger.error(f"Index build failed: {exc}")
        print(f"✗ Index build failed: {exc}")
        raise SystemExit(1) from exc
    except Exception as exc:
        logger.error(f"Unexpected error during index build: {exc}", exc_info=True)
        print(f"✗ Unexpected error: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
