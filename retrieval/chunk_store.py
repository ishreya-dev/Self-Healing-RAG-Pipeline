"""
Chunk metadata store for document retrieval.

Per TRD Section 5.1: 'Chunk assembly: fetch full text and metadata from chunk store'.
Backed by a pickle file for simplicity; swap for a real KV/document store in production.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List

from config.settings import settings
from graph.state import Chunk
from observability.logger import get_logger

logger = get_logger(__name__)


class ChunkStoreError(Exception):
    """Raised when chunk store operations fail."""
    pass


class ChunkStore:
    """Persistent storage for document chunks with metadata.
    
    Provides efficient retrieval of chunks by index, with support for
    batch operations and automatic persistence to disk.
    """
    
    def __init__(self, path: str):
        """Initialize the chunk store.
        
        Args:
            path: Path to the pickle file for chunk storage
        """
        self.path = Path(path)
        self._chunks: List[Chunk] = []
    
    def load(self) -> None:
        """Load chunks from disk.
        
        Raises:
            ChunkStoreError: If loading fails
        """
        try:
            if not self.path.exists():
                logger.warning(f"Chunk store file not found at {self.path}, starting with empty store")
                self._chunks = []
                return
            
            with open(self.path, "rb") as f:
                self._chunks = pickle.load(f)
            
            logger.info(
                "Loaded chunks from disk",
                extra={"fields": {"count": len(self._chunks), "path": str(self.path)}},
            )
            
        except Exception as exc:
            logger.error(f"Failed to load chunk store: {exc}", exc_info=True)
            raise ChunkStoreError(f"Failed to load chunk store: {exc}") from exc
    
    def save(self, chunks: List[Chunk]) -> None:
        """Save chunks to disk.
        
        Args:
            chunks: List of Chunk objects to save
            
        Raises:
            ChunkStoreError: If saving fails
        """
        try:
            self._chunks = chunks
            
            # Ensure parent directory exists
            self.path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.path, "wb") as f:
                pickle.dump(chunks, f)
            
            logger.info(
                "Saved chunks to disk",
                extra={"fields": {"count": len(chunks), "path": str(self.path)}},
            )
            
        except Exception as exc:
            logger.error(f"Failed to save chunk store: {exc}", exc_info=True)
            raise ChunkStoreError(f"Failed to save chunk store: {exc}") from exc
    
    def get_by_index(self, idx: int) -> Chunk:
        """Get a single chunk by its index.
        
        Args:
            idx: Index of the chunk to retrieve
            
        Returns:
            Chunk object at the given index
            
        Raises:
            IndexError: If index is out of range
        """
        if not 0 <= idx < len(self._chunks):
            raise IndexError(f"Chunk index {idx} out of range (store has {len(self._chunks)} chunks)")
        return self._chunks[idx]
    
    def get_by_indices(self, indices: List[int]) -> List[Chunk]:
        """Get multiple chunks by their indices.
        
        Args:
            indices: List of chunk indices to retrieve
            
        Returns:
            List of Chunk objects at the given indices (invalid indices are skipped)
        """
        return [self._chunks[i] for i in indices if 0 <= i < len(self._chunks)]
    
    def __len__(self) -> int:
        """Return the number of chunks in the store."""
        return len(self._chunks)
    
    def __iter__(self):
        """Iterate over all chunks."""
        return iter(self._chunks)


_chunk_store: ChunkStore | None = None


def get_chunk_store() -> ChunkStore:
    """Get the singleton chunk store instance.
    
    Returns:
        ChunkStore instance loaded with chunks from settings.chunk_store_path
    """
    global _chunk_store
    if _chunk_store is None:
        _chunk_store = ChunkStore(settings.chunk_store_path)
        _chunk_store.load()
    return _chunk_store
