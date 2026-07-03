"""
Local embedding provider using SentenceTransformer.

Provides embedding generation using locally-loaded models.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from config.settings import settings
from observability.logger import get_logger

logger = get_logger(__name__)


class LocalEmbeddingProvider:
    """Local embedding provider using SentenceTransformer.
    
    Provides embedding generation using locally-loaded models.
    Model is loaded once and reused for all requests.
    """
    
    def __init__(self, model_name: Optional[str] = None):
        """Initialize local embedding provider.
        
        Args:
            model_name: Model name (uses settings.EMBEDDING_MODEL if not provided)
        """
        self.model_name = model_name or getattr(settings, "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self._model = None
    
    def _get_model(self):
        """Get or load the SentenceTransformer model (singleton pattern).
        
        Returns:
            SentenceTransformer model instance
        """
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading local embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
                logger.info(f"Successfully loaded embedding model: {self.model_name}")
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required for local embeddings. "
                    "Install it with: pip install sentence-transformers"
                ) from exc
            except Exception as exc:
                logger.error(f"Failed to load embedding model: {exc}", exc_info=True)
                raise RuntimeError(f"Failed to load embedding model: {exc}") from exc
        
        return self._model
    
    def embed(self, text: str) -> np.ndarray:
        """Generate embedding for a single text.
        
        Args:
            text: Input text to embed
            
        Returns:
            Normalized embedding vector as float32 numpy array
        """
        try:
            model = self._get_model()
            vec = model.encode(text, normalize_embeddings=True)
            return np.asarray(vec, dtype="float32")
        except Exception as exc:
            logger.error(f"Embedding generation failed: {exc}", exc_info=True)
            raise
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a batch of texts.
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            Array of normalized embedding vectors as float32 numpy array
        """
        try:
            model = self._get_model()
            vecs = model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype="float32")
        except Exception as exc:
            logger.error(f"Batch embedding generation failed: {exc}", exc_info=True)
            raise
    
    def get_model_name(self) -> str:
        """Get the name of the loaded model.
        
        Returns:
            Model name string
        """
        return self.model_name